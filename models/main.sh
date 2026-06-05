export LOG_LEVEL=INFO
export LOG_FILE=/home/wentao/base-actor/models/10/main.log
python main.py 10/initialize.json
python main.py 10/pretrain.json
python main.py 10/finetune.json
