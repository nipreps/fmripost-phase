# fMRIPost-phase Docker Container Image distribution
#
# MIT License
#
# Copyright (c) The NiPreps Developers
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Ubuntu 22.04 LTS - Jammy
ARG BASE_IMAGE=ubuntu:jammy-20240125

#
# Build pixi environment
# The default environment includes Python and the scientific stack (conda-forge),
# ANTs, Node.js (for svgo and bids-validator), pandoc, and fMRIPost-phase.
#
FROM ghcr.io/prefix-dev/pixi:0.85.0 AS build
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
                    ca-certificates \
                    git && \
    apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*
# Run post-link scripts during install, but use global to keep out of source tree
RUN pixi config set --global run-post-link-scripts insecure

# Install dependencies before the package itself to leverage caching
RUN mkdir /app
COPY pixi.lock pyproject.toml /app
WORKDIR /app
RUN --mount=type=cache,target=/root/.cache/rattler pixi install -e default --frozen --skip fmripost-phase
RUN --mount=type=cache,target=/root/.npm pixi run --as-is -e default npm install -g svgo@^3.2.0 bids-validator@1.14.10
# Note that PATH gets hard-coded. Remove it and re-apply in final image
RUN pixi shell-hook -e default --as-is | grep -v PATH > /shell-hook.sh

# Finally, install the package
COPY . /app
RUN --mount=type=cache,target=/root/.cache/rattler pixi install -e default --frozen

#
# Download stages
#

# Utilities for downloading packages
FROM ${BASE_IMAGE} AS downloader
# Bump the date to current to refresh curl/certificates/etc
RUN echo "2023.07.20"
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
                    binutils \
                    bzip2 \
                    ca-certificates \
                    curl \
                    unzip && \
    apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# AFNI
FROM downloader AS afni
# Bump the date to current to update AFNI
RUN echo "2023.07.20"
RUN mkdir -p /opt/afni-latest \
    && curl -fsSL --retry 5 https://afni.nimh.nih.gov/pub/dist/tgz/linux_openmp_64.tgz \
    | tar -xz -C /opt/afni-latest --strip-components 1 \
    --exclude "linux_openmp_64/*.gz" \
    --exclude "linux_openmp_64/funstuff" \
    --exclude "linux_openmp_64/shiny" \
    --exclude "linux_openmp_64/afnipy" \
    --exclude "linux_openmp_64/lib/RetroTS" \
    --exclude "linux_openmp_64/lib_RetroTS" \
    --exclude "linux_openmp_64/meica.libs" \
    # Keep only what we use
    && find /opt/afni-latest -type f -not -name "3dTshift" -delete

# ROMEO (phase unwrapping), compiled with its own Julia runtime
FROM downloader AS romeo
ARG ROMEO_VERSION=3.2.8
RUN mkdir -p /opt/romeo \
    && curl -fsSL --retry 5 \
         "https://github.com/korbinian90/ROMEO/releases/download/v${ROMEO_VERSION}/romeo_linux_${ROMEO_VERSION}.tar.gz" \
    | tar -xz -C /opt/romeo --strip-components 1 \
    && /opt/romeo/bin/romeo --version

# LayNii (phase jolt, jump and Laplacian)
FROM downloader AS laynii
ARG LAYNII_VERSION=2.10.0
RUN curl -fsSL --retry 5 -o /tmp/laynii.zip \
         "https://github.com/layerfMRI/LAYNII/releases/download/v${LAYNII_VERSION}/LayNii_v${LAYNII_VERSION}_Linux64.zip" \
    && mkdir -p /tmp/laynii /opt/laynii \
    && unzip -q /tmp/laynii.zip -d /tmp/laynii \
    # Keep only the programs that fMRIPost-Phase uses
    && find /tmp/laynii -type f \( -name LN2_PHASE_JOLT -o -name LN2_PHASE_LAPLACIAN -o -name LICENSE \) \
         -exec cp {} /opt/laynii/ \; \
    && chmod +x /opt/laynii/LN2_PHASE_JOLT /opt/laynii/LN2_PHASE_LAPLACIAN \
    && rm -rf /tmp/laynii /tmp/laynii.zip

# QSMxT (QSM field mapping, background field removal, and dipole inversion), a static
# (musl) build, so it does not depend on the base image's glibc
FROM downloader AS qsmxt
ARG QSMXT_VERSION=13.2.0
ARG QSMXT_SHA256=e8f80672bc3e3b4c19d7435cc77f644fa486510fb06f1a20b2f4fa314efc29b7
RUN mkdir -p /opt/qsmxt /tmp/qsmxt \
    && curl -fsSL --retry 5 -o /tmp/qsmxt.tar.gz \
         "https://github.com/QSMxT/QSMxT/releases/download/v${QSMXT_VERSION}/qsmxt-v${QSMXT_VERSION}-x86_64-unknown-linux-musl.tar.gz" \
    && echo "${QSMXT_SHA256}  /tmp/qsmxt.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/qsmxt.tar.gz -C /tmp/qsmxt \
    # Keep only qsmxt itself (the archive also ships dcm2niix), and its license
    && cp /tmp/qsmxt/qsmxt /opt/qsmxt/ \
    && curl -fsSL --retry 5 -o /opt/qsmxt/LICENSE \
         "https://raw.githubusercontent.com/QSMxT/QSMxT/v${QSMXT_VERSION}/LICENSE" \
    && rm -rf /tmp/qsmxt /tmp/qsmxt.tar.gz \
    && /opt/qsmxt/qsmxt --version

# svht_denoise (thermal denoising), built from source with the system zlib
FROM ${BASE_IMAGE} AS svht
# 0.1.20261001
ARG SVHT_COMMIT=f04dbceabf50eea7eaeff736c399b44976f88b1d
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
                    ca-certificates \
                    gcc \
                    git \
                    libc-dev \
                    make \
                    zlib1g-dev && \
    apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*
RUN git clone https://github.com/PennLINC/svht_denoise.git /src/svht_denoise \
    && git -C /src/svht_denoise checkout "${SVHT_COMMIT}" \
    && make -C /src/svht_denoise/src ZLIBNG=0 \
    && mkdir -p /opt/svht_denoise \
    && cp /src/svht_denoise/src/svht_denoise /src/svht_denoise/LICENSE /opt/svht_denoise/ \
    && /opt/svht_denoise/svht_denoise -version

#
# Pre-fetch templates
#
FROM ghcr.io/astral-sh/uv:python3.14-alpine AS templates
ENV TEMPLATEFLOW_HOME="/templateflow"
RUN uv pip install --system templateflow
COPY scripts/fetch_templates.py fetch_templates.py
RUN python fetch_templates.py

#
# Main stage
#
FROM ${BASE_IMAGE} AS fmripost_phase

# Configure apt
ENV DEBIAN_FRONTEND="noninteractive" \
    LANG="en_US.UTF-8" \
    LC_ALL="en_US.UTF-8"

# Some baseline tools
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
                    ca-certificates \
                    curl \
                    gcc \
                    git \
                    gnupg \
                    libc-dev \
                    lsb-release \
                    netbase && \
    apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# Configure PPAs for libpng12 and libxp6
RUN GNUPGHOME=/tmp gpg --keyserver hkps://keyserver.ubuntu.com --no-default-keyring --keyring /usr/share/keyrings/linuxuprising.gpg --recv 0xEA8CACC073C3DB2A \
    && GNUPGHOME=/tmp gpg --keyserver hkps://keyserver.ubuntu.com --no-default-keyring --keyring /usr/share/keyrings/zeehio.gpg --recv 0xA1301338A3A48C4A \
    && echo "deb [signed-by=/usr/share/keyrings/linuxuprising.gpg] https://ppa.launchpadcontent.net/linuxuprising/libpng12/ubuntu jammy main" > /etc/apt/sources.list.d/linuxuprising.list \
    && echo "deb [signed-by=/usr/share/keyrings/zeehio.gpg] https://ppa.launchpadcontent.net/zeehio/libxp/ubuntu jammy main" > /etc/apt/sources.list.d/zeehio.list

# Dependencies for AFNI; requires a discontinued multiarch-support package from bionic (18.04)
# 3dTshift is the only AFNI program kept, and it only links these X11 and PNG libraries
RUN apt-get update -qq \
    && curl -sSL --retry 5 -o /tmp/multiarch.deb http://archive.ubuntu.com/ubuntu/pool/main/g/glibc/multiarch-support_2.27-3ubuntu1.5_amd64.deb \
    && dpkg -i /tmp/multiarch.deb \
    && rm /tmp/multiarch.deb \
    && apt-get install -y -q --no-install-recommends \
           libice6 \
           libpng12-0 \
           libsm6 \
           libx11-6 \
           libxext6 \
           libxft2 \
           libxmu6 \
           libxp6 \
           libxpm4 \
           libxt6 \
    && apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/* \
    && ldconfig

# Install files from stages
COPY --from=afni /opt/afni-latest /opt/afni-latest
COPY --from=romeo /opt/romeo /opt/romeo
COPY --from=laynii /opt/laynii /opt/laynii
COPY --from=svht /opt/svht_denoise /opt/svht_denoise
COPY --from=qsmxt /opt/qsmxt /opt/qsmxt

# ROMEO, LayNii, svht_denoise, and QSMxT config
# /opt/romeo/bin also holds the Julia runtime that ROMEO was compiled with
ENV PATH="/opt/romeo/bin:/opt/laynii:/opt/svht_denoise:/opt/qsmxt:$PATH"

# AFNI config
ENV PATH="/opt/afni-latest:$PATH" \
    AFNI_IMSAVE_WARNINGS="NO" \
    AFNI_PLUGINPATH="/opt/afni-latest"

# Create a shared $HOME directory
RUN useradd -m -s /bin/bash -G users fmripost_phase
WORKDIR /home/fmripost_phase
ENV HOME="/home/fmripost_phase" \
    LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"

# The environment must keep its build path: conda packages hard-code their prefix
COPY --link --from=build /app/.pixi/envs/default /app/.pixi/envs/default
COPY --link --from=build /shell-hook.sh /shell-hook.sh
RUN cat /shell-hook.sh >> $HOME/.bashrc
ENV PATH="/app/.pixi/envs/default/bin:$PATH" \
    CPATH="/app/.pixi/envs/default/include:$CPATH" \
    LD_LIBRARY_PATH="/app/.pixi/envs/default/lib:$LD_LIBRARY_PATH"

# Templates that (nearly) every run uses; see scripts/fetch_templates.py
COPY --link --from=templates /templateflow /home/fmripost_phase/.cache/templateflow
RUN chmod -R go=u $HOME/.cache/templateflow

ENV LANG="C.UTF-8" \
    LC_ALL="C.UTF-8" \
    PYTHONNOUSERSITE=1

# Unless otherwise specified each process should only use one thread - nipype
# will handle parallelization
ENV MKL_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

RUN find $HOME -type d -exec chmod go=u {} + && \
    find $HOME -type f -exec chmod go=u {} + && \
    rm -rf $HOME/.npm $HOME/.conda $HOME/.empty

# For detecting the container
ENV IS_DOCKER_8395080871=1

RUN ldconfig
WORKDIR /tmp
ENTRYPOINT ["/app/.pixi/envs/default/bin/fmripost-phase"]

ARG BUILD_DATE
ARG VCS_REF
ARG VERSION
LABEL org.label-schema.build-date=$BUILD_DATE \
      org.label-schema.name="fMRIPost-phase" \
      org.label-schema.description="fMRIPost-phase - fMRI post-processing with phase data" \
      org.label-schema.url="https://fmripost_phase.org" \
      org.label-schema.vcs-ref=$VCS_REF \
      org.label-schema.vcs-url="https://github.com/nipreps/fmripost_phase" \
      org.label-schema.version=$VERSION \
      org.label-schema.schema-version="1.0"
