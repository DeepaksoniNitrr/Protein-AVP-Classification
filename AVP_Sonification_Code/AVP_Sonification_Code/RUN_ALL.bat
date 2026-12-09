@echo off
REM ---------------------------------------------------------------------------
REM Full pipeline, Windows. Put the ENNAVIA FASTA files in data\raw first
REM (see data\README.md). No dataset ships with this package.
REM
REM The ablation step trains 180 models and takes hours on a GPU; comment it
REM out if you only want the four selected configurations.
REM ---------------------------------------------------------------------------
setlocal

set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe

echo === 0/8  installation check (no dataset needed) ===
%PY% run.py selftest || goto :failed

echo.
echo === 1/8  sequence-level 70:15:15 partition ===
%PY% run.py splits --subset all || goto :failed

echo.
echo === 2/8  sonification: peptide -^> WAV ===
%PY% run.py sonify --subset all || goto :failed

echo.
echo === 3/8  spectral images: WAV -^> PNG ===
%PY% run.py images --subset all --representation spectrogram || goto :failed

echo.
echo === 4/8  leakage verification ===
%PY% run.py verify --subset all || goto :failed

echo.
echo === 5/8  selected configuration per subset, five seeds ===
%PY% run.py train --subset A --model inceptionv3 --attention se  || goto :failed
%PY% run.py train --subset B --model inceptionv3 --attention se  || goto :failed
%PY% run.py train --subset C --model resnet50    --attention cbam || goto :failed
%PY% run.py train --subset D --model resnet50    --attention cbam || goto :failed

echo.
echo === 6/8  backbone and attention ablation: 9 configurations x 5 seeds x 4 subsets ===
%PY% run.py ablation --subset all --no-checkpoint || goto :failed

echo.
echo === 7/8  random amino-acid-to-frequency mapping control (ENNAVIA-B) ===
%PY% run.py sonify  --subset B --mapping random --audio-dir data\audio_random  || goto :failed
%PY% run.py images  --subset B --mapping random --audio-dir data\audio_random --images-dir data\images_random || goto :failed
%PY% run.py control --subset B || goto :failed

echo.
echo === 8/8  tables and figures ===
%PY% run.py tables || goto :failed
%PY% run.py figures --subset all || goto :failed
%PY% run.py gradcam --subset B --seed 3407 || goto :failed

echo.
echo All stages finished. Tables: results\tables   Figures: results\figures
goto :eof

:failed
echo.
echo A stage failed with exit code %errorlevel%. Nothing after it was run.
exit /b %errorlevel%
