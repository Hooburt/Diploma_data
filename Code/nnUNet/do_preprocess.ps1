Start-Process -FilePath PowerShell -ArgumentList "-NoExit", "-Command", "& {conda activate nn_UNet; nnUNetv2_plan_and_preprocess -d 400 -pl nnUNetPlannerResEncM}"
