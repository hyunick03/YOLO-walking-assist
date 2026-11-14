@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Run ONLY after inspecting AI-Hub and Roboflow preview JPG and class definitions.
py -3 kickboard_pipeline.py build --base "C:\YOLO_dataset_linked" --xml "C:\빅분실" --rf "C:\빅분실\roboflow" --out "C:\YOLO_kickboard_experiments" --reviewed
echo.
pause
