FROM nvcr.io/nvidia/pytorch:23.10-py3

# REPO_DIR contains the path of the repo inside the container, which is 
# expected to be mounted inside and not copied (this is a dev env)
ARG REPO_DIR=./
ARG USERID=1000
ARG GROUPID=1000
ARG USERNAME=containeruser
ARG DEBIAN_FRONTEND=noninteractive

ENV TZ=Europe/Rome
# if using ray for experiments, set the legacy output style (less verbose)
ENV RAY_AIR_NEW_OUTPUT=0
ENV REPO_DIR=${REPO_DIR}

RUN apt-get update -y && apt-get install -y git-flow sudo libffi-dev build-essential ffmpeg libsm6 libxext6
RUN groupadd -g $GROUPID aio2group
RUN useradd -ms /bin/bash -u $USERID -g $GROUPID $USERNAME

# Make sudo easy to use inside the container
RUN echo "$USERNAME ALL=(ALL:ALL) NOPASSWD: ALL" | tee /etc/sudoers.d/$USERNAME

RUN pip install --upgrade pip

COPY entrypoint.sh /opt/app/entrypoint.sh

ENTRYPOINT [ "bash", "/opt/app/entrypoint.sh" ]
CMD [ "bash" ]