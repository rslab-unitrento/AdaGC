#!/bin/bash
sudo pip install opencv-fixer==0.2.5
sudo python -c "from opencv_fixer import AutoFix; AutoFix()"
sudo pip install -e $REPO_DIR
exec "$@"