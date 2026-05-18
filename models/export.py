import algorithm
import json
import multiprocessing as mp
import sys

configs = json.load(open(sys.argv[1], "r"))
checkpoint_pt = sys.argv[2]
output_path = sys.argv[3]

model_queue = mp.Queue(1)
trainer = algorithm.Trainer(configs["actor_params"], configs["critic_params"], **configs["trainer_params"])
trainer.read(checkpoint_pt)
trainer.compile(model_queue)
buffer = model_queue.get()

with open(output_path, "wb") as file:
    file.write(buffer.getvalue())

