export LOG_LEVEL=INFO
export OMP_NUM_THREADS=1

export LOG_FILE=/home/wentao/base-actor/results/trajectories/base-actor/9/16384.log
python trajectories.py 9/16384.json

export LOG_FILE=/home/wentao/base-actor/results/trajectories/base-actor/9/114688.log
python trajectories.py 9/114688.json
