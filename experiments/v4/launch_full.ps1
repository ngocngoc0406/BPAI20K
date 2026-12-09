Set-Location d:\SanphambpAI
while (-not (Select-String -Path data\processed\features_vis\log_all.txt -Pattern "DONE" -Quiet)) { Start-Sleep 30 }
$env:PYTHONIOENCODING = "utf-8"
cmd /c ".venv\Scripts\python.exe -m scripts.run_newinfo_study --ids all --sources rel2,depth,dino,mb --fusion early,late --seeds 42,43,44,45,46 --tag all_full_bag5 >> experiments\v4\log_newinfo_full.txt 2>&1"
Add-Content experiments\v4\log_newinfo_full.txt "FULLDONE"
