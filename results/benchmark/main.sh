python predictions.py /home/wentao/base-actor/results/trajectories/geometry-force/3/trajectories.pt geometry-force/ermsd.pt
python steps.py final/stable.csv RMSD /home/wentao/base-actor/data/test/test.db length Length final/stable.png
python benchmark.py final/models.json
python models.py final/models.csv /home/wentao/base-actor/data/test/test.db length Length final/models.png
