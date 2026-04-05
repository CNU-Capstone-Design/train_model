#!/bin/bash
# =================================================================
# Phase 1: ckpt_epoch0056.pth 저장 대기 (epoch 51 완료)
# Phase 2: train_korean.py 프로세스 종료
# Phase 3: SF-GAN (sfgan/train.py) CelebA-256 학습 시작
# Phase 4: SF-GAN 매 체크포인트마다 로그, 완료 후 벤치마크 실행
# =================================================================

PYTHON=/home/jungbug/miniconda3/envs/torch/bin/python
CAPSTONE=/home/jungbug/coding/capstone
BENCH=$CAPSTONE/benchmark
LOG=$BENCH/watch.log

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

log "=== Watcher started ==="
log "Phase 1: Waiting for ckpt_epoch0056.pth (epoch 51)..."

# ── Phase 1: epoch 51 체크포인트 대기 ───────────────────────────
TARGET_CKPT=$CAPSTONE/region_inversion/checkpoints_korean/ckpt_epoch0056.pth
while [ ! -f "$TARGET_CKPT" ]; do
    LATEST=$(ls -t $CAPSTONE/region_inversion/checkpoints_korean/*.pth 2>/dev/null | head -1)
    log "Waiting... latest: $(basename $LATEST 2>/dev/null)"
    sleep 60
done
log "ckpt_epoch0056.pth saved! Epoch 51 done."

# ── Phase 2: Korean 학습 종료 ────────────────────────────────────
log "Phase 2: Killing train_korean.py..."
pkill -f "train_korean.py"
sleep 5
log "Korean training stopped."

# ── Phase 3: SF-GAN 학습 시작 ────────────────────────────────────
log ""
log "=== Phase 3: Starting SF-GAN training on CelebA-256 ==="
cd $CAPSTONE/sfgan
nohup $PYTHON train.py > $CAPSTONE/sfgan/train.log 2>&1 &
SFGAN_PID=$!
log "SF-GAN PID: $SFGAN_PID"

# SF-GAN 완료 대기 (매 체크포인트마다 로그)
LAST_CKPT_COUNT=0
while kill -0 $SFGAN_PID 2>/dev/null; do
    CURRENT=$(ls $CAPSTONE/sfgan/checkpoints/*.pth 2>/dev/null | wc -l)
    if [ "$CURRENT" -gt "$LAST_CKPT_COUNT" ]; then
        LATEST=$(ls -t $CAPSTONE/sfgan/checkpoints/*.pth 2>/dev/null | head -1)
        log "SF-GAN checkpoint saved: $(basename $LATEST)"
        LAST_CKPT_COUNT=$CURRENT
    fi
    sleep 60
done
log "SF-GAN training finished!"

# ── Phase 4: 벤치마크 ───────────────────────────────────────────
log ""
log "=== Phase 4: Running benchmark ==="
bash $BENCH/run_all.sh 2>&1 | tee -a $LOG
log "=== All done! → $BENCH/metrics.json ==="
