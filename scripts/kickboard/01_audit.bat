@echo off
chcp 65001 >nul
cd /d "%~dp0"
py -3 kickboard_pipeline.py audit --base "C:\YOLO_dataset_linked" --xml "C:\빅분실" --rf "C:\빅분실\roboflow" --out "C:\YOLO_kickboard_experiments"
echo.
echo Check C:\YOLO_kickboard_experiments\audit\ for preview JPG and report JSON.
pause
