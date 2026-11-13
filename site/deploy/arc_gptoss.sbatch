#!/bin/bash
# Serve gpt-oss-20b on one ARC GPU and expose it on the VPS through a reverse tunnel.
# Draft: check that compute nodes allow outbound ssh before relying on this.
#SBATCH -J gptoss-playground
#SBATCH -A collab
#SBATCH -p l40s_normal_q
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/gptoss-%j.out

: "${VPS:?set VPS=user@host}"
PORT=${PORT:-8001}
source /projects/collab/env/vllm/bin/activate
vllm serve openai/gpt-oss-20b --port "$PORT" --max-model-len 32768 &
until curl -sf "localhost:$PORT/v1/models" >/dev/null; do sleep 10; done
# -R binds on the VPS loopback; the gateway reaches it via host.docker.internal
exec ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -R "$PORT:localhost:$PORT" "$VPS"
