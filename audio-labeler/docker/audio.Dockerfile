# Audio labeler image: the event detector, BirdNET on CPU and the grid at /hub/audio/.
# Small on purpose (no torch, no TensorFlow): BirdNET runs on ai-edge-litert, the
# TFLite runtime, and nothing here needs a GPU.
#
# The lock is regenerated on purpose, never on its own, in a throwaway container:
#
#   docker run --rm python:3.12-slim sh -c 'pip install -q numpy scipy soundfile \
#     ai-edge-litert pillow "psycopg[binary]" && pip check >&2 && pip freeze'
FROM python:3.12-slim

COPY docker/requirements-audio.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --no-deps --root-user-action=ignore -r /tmp/requirements.txt \
 && pip check

# BirdNET V2.4 (CC BY-NC-SA 4.0), the same model file the thesis used: taken from the
# birdnetlib wheel, without installing birdnetlib or its dependencies.
ARG BIRDNETLIB=0.18.1
RUN pip download --no-cache-dir --no-deps -q \
      "birdnetlib==${BIRDNETLIB}" -d /tmp/w \
 && python -c "import zipfile, glob, os; z = zipfile.ZipFile(glob.glob('/tmp/w/*.whl')[0]); \
os.makedirs('/opt/birdnet'); \
[open('/opt/birdnet/' + os.path.basename(n), 'wb').write(z.read(n)) for n in z.namelist() \
 if n.startswith('birdnetlib/models/analyzer/') and (n.endswith('Model_FP32.tflite') \
 or n.endswith('Labels.txt') or n.endswith('LICENSE'))]" \
 && rm -rf /tmp/w && ls -la /opt/birdnet

WORKDIR /app
COPY audio/ audio/
ENV PYTHONUNBUFFERED=1 BIRDNET_DIR=/opt/birdnet
