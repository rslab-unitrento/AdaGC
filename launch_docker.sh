#!/bin/bash
# $1: data folder path to mount in the /data path inside the container
# NOTE: home folder is always mounted inside the container
docker stop AdaGC_$USER
docker rm AdaGC_$USER
docker build --build-arg="USERID=$(id -u)" \
    --build-arg="GROUPID=$(id -g)" \
    --build-arg="USERNAME=$USER" \
    --build-arg="REPO_DIR=$(pwd)" \
    -t $USER/AdaGC:23.10-py3 .
docker run -it -h $(hostname)_AdaGC --name AdaGC_$USER \
    --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -d \
    -u $(id -u):$(id -g) \
    -v .:/home/$USER \
    -v $1:/data \
    -w /home/$USER \
    $USER/AdaGC:23.10-py3
