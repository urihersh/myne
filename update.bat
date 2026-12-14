@echo off
REM Update Myne: pull the latest code, rebuild the containers and restart them.
REM Double-click this file, or run it from a terminal. Your data folder is kept.
cd /d "%~dp0"

echo Pulling latest code...
git pull || goto :error

echo.
echo Rebuilding and restarting containers (can take a while if Docker has no build cache)...
docker compose up -d --build || goto :error

echo.
docker compose ps
echo.
echo Done. Containers may take a minute or two to show as healthy.
pause
exit /b 0

:error
echo.
echo Update failed - see the messages above.
pause
exit /b 1
