# Activate the first process
Start-Process -FilePath PowerShell -ArgumentList "-NoExit", "-Command", "& {conda activate nn_UNet; `$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; `$env:CUDA_VISIBLE_DEVICES=1; nnUNetv2_train 403 2d 4 -p nnUNetResEncUNetMPlans --npz}"

# Activate the second process
Start-Process -FilePath PowerShell -ArgumentList "-NoExit", "-Command", "& {conda activate nn_UNet; `$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; `$env:CUDA_VISIBLE_DEVICES=2; nnUNetv2_train 403 2d 3 -p nnUNetResEncUNetMPlans --npz}"


# Bus IDs
# 00000000:15:00.0 .. 21
# 00000000:2D:00.0 .. 45
# 00000000:99:00.0 .. 153