export LOG_LEVEL=INFO

export LOG_FILE=/home/wentao/base-actor/results/trajectory/8/trajectory.log
python trajectory.py 8/589824-initial.json
python trajectory.py 8/589824-simrna.json
python trajectory.py 8/589824-alphafold3.json
