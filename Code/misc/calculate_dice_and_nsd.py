import os
import cv2
import numpy as np

def dice_coefficient(img1, img2):
	img1 = img1.astype(bool)
	img2 = img2.astype(bool)
	if img1.sum() + img2.sum() == 0:
		return 1.0, True  # Both masks are empty
	intersection = np.logical_and(img1, img2).sum()
	dice = 2. * intersection / (img1.sum() + img2.sum())
	return dice, False

def normalized_surface_distance(mask_gt, mask_pred, tolerance_px=2):
	gt = (mask_gt > 0)
	pr = (mask_pred > 0)

	if not gt.any() and not pr.any():
		return 1.0, True # Both masks are empty, output 1
	if not gt.any() or not pr.any():
		return 0.0, False # One of them is empty the other one is not, output 0

	# Get borders with erosion (3x3 kernel)
	k = np.ones((3, 3), np.uint8)
	gt_erode = cv2.erode(gt.astype(np.uint8), k, iterations=1).astype(bool)
	pr_erode = cv2.erode(pr.astype(np.uint8), k, iterations=1).astype(bool)
	surf_gt = np.logical_xor(gt, gt_erode)
	surf_pr = np.logical_xor(pr, pr_erode)

	# Get distances
	dt_gt_in  = cv2.distanceTransform(gt.astype(np.uint8), cv2.DIST_L2, 3)
	dt_gt_out = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, 3)
	dt_pr_in  = cv2.distanceTransform(pr.astype(np.uint8), cv2.DIST_L2, 3)
	dt_pr_out = cv2.distanceTransform((~pr).astype(np.uint8), cv2.DIST_L2, 3)

	dist_to_gt_boundary = np.where(gt, dt_gt_in, dt_gt_out)
	dist_to_pr_boundary = np.where(pr, dt_pr_in, dt_pr_out)

	d_pr_to_gt = dist_to_gt_boundary[surf_pr]
	d_gt_to_pr = dist_to_pr_boundary[surf_gt]

	fn_gt = np.mean(d_gt_to_pr <= float(tolerance_px)) if d_gt_to_pr.size else 0.0
	fn_pr = np.mean(d_pr_to_gt <= float(tolerance_px)) if d_pr_to_gt.size else 0.0
	nsd = 0.5 * (fn_gt + fn_pr)
	return nsd, False

def main(dir1, dir2, output_file_dice, output_file_nsd):
	files1 = set(os.listdir(dir1))
	files2 = os.listdir(dir2)

	files2_map = {}
	for f in files2:
		name, ext = os.path.splitext(f)
		if name.endswith('_0000'):
			base_name = name[:-5] + ext
			files2_map[base_name] = f

	common_files = sorted(set(files1).intersection(files2_map.keys()))

	if not common_files:
		print("No matching image files found")
		return

	results_dice = []
	results_nsd = {1: [], 2: [], 3: []}
	empty_empty_count_dice = 0
	empty_empty_count_nsd = {1: 0, 2: 0, 3: 0}

	with open(output_file_dice, 'w') as f_dice, open(output_file_nsd, 'w') as f_nsd:
		for filename in common_files:
			path1 = os.path.join(dir1, filename)
			path2 = os.path.join(dir2, files2_map[filename])
			img1 = cv2.imread(path1, cv2.IMREAD_GRAYSCALE)
			img2 = cv2.imread(path2, cv2.IMREAD_GRAYSCALE)

			if img1 is None or img2 is None:
				f_dice.write(f"{filename}: Could not read one or both images\n")
				f_nsd.write(f"{filename}: Could not read one or both images\n")
				continue
			if img1.shape != img2.shape:
				f_dice.write(f"{filename}: Shape mismatch {img1.shape} vs {img2.shape}\n")
				f_nsd.write(f"{filename}: Shape mismatch {img1.shape} vs {img2.shape}\n")
				continue

			# Calculate DSC
			dice, is_empty_dice = dice_coefficient(img1, img2)
			results_dice.append((filename, dice))
			if is_empty_dice:
				empty_empty_count_dice += 1
				f_dice.write(f"{filename}: Dice = {dice:.4f} (empty masks)\n")
			else:
				f_dice.write(f"{filename}: Dice = {dice:.4f}\n")

			# Calculate NSD at tau 1, 2, 3
			nsd_values = {}
			for tol in [1, 2, 3]:
				nsd, is_empty_nsd = normalized_surface_distance(img1, img2, tolerance_px=tol)
				results_nsd[tol].append((filename, nsd))
				nsd_values[tol] = (nsd, is_empty_nsd)
				if is_empty_nsd:
					empty_empty_count_nsd[tol] += 1

			f_nsd.write(f"{filename}: " +
						f"NSD@1px={nsd_values[1][0]:.4f} " +
						f"NSD@2px={nsd_values[2][0]:.4f} " +
						f"NSD@3px={nsd_values[3][0]:.4f}")
			if any(v[1] for v in nsd_values.values()):
				f_nsd.write(" (empty masks)\n")
			else:
				f_nsd.write("\n")

			print(filename + ": DONE")

		if results_dice:
			all_scores = [s for _, s in results_dice]
			f_dice.write("\nSummary:\n")
			f_dice.write(f"Total comparisons: {len(results_dice)}\n")
			f_dice.write(f"Empty-empty comparisons: {empty_empty_count_dice}\n")
			f_dice.write(f"Mean Dice: {np.mean(all_scores):.4f}, Std: {np.std(all_scores):.4f}\n")
			f_dice.write(f"Min Dice: {min(all_scores):.4f}, Max Dice: {max(all_scores):.4f}\n")

		for tol in [1, 2, 3]:
			scores = [s for _, s in results_nsd[tol]]
			if scores:
				f_nsd.write(f"\nSummary (NSD@{tol}px):\n")
				f_nsd.write(f"Total comparisons: {len(scores)}\n")
				f_nsd.write(f"Empty-empty comparisons: {empty_empty_count_nsd[tol]}\n")
				f_nsd.write(f"Mean NSD: {np.mean(scores):.4f}, Std: {np.std(scores):.4f}\n")
				f_nsd.write(f"Min NSD: {min(scores):.4f}, Max NSD: {max(scores):.4f}\n")

if __name__ == "__main__":
	dir1 = "PATH/TO/INFFERENCE"
	dir2 = "PATH/TO/GROUND_TRUTH"
	output_file_dice = dir1 + "/dice_similarity_results.txt"
	output_file_nsd = "./403_nsd_results.txt"

	main(dir1, dir2, output_file_dice, output_file_nsd)
