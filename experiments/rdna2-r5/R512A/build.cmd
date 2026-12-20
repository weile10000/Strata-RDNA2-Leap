@echo off
call "E:\Tools\VSBuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
python -X utf8 build.py || exit /b 1
python -X utf8 tracebuild.py || exit /b 1
python -X utf8 replaybuild.py || exit /b 1
for %%i in (r512a r512t r512r) do "E:\Tools\dev\ninja\ninja.exe" -C F:\strata-r5-lp-build -f %%i.ninja -j 4 %%i.exe || exit /b 1
