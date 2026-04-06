#!/bin/bash
# start_recorder.sh
export DISPLAY=:0
export DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus"

cd /home/thomaskyn/Documents/dev/AudioToTextApp
nohup /home/thomaskyn/Documents/dev/AudioToTextApp/.venv/bin/python3 recorder.py > /dev/null 2>&1 &
