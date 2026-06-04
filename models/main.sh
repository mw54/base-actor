# export OMP_NUM_THREADS=1
export LOG_LEVEL=INFO
export LOG_FILE=/home/wentao/base-actor/models/9/pretrain.log
# python main.py 9/pretrain.json
export LOG_FILE=/home/wentao/base-actor/models/9/finetune.log
python main.py 9/finetune.json
