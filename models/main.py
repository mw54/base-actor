import algorithm
import environment
import multiprocessing as mp
import json
import sys
import os

mp.set_start_method('spawn', force=True)

if __name__ == "__main__":
    configs = json.load(open(sys.argv[1], "r"))
    open(os.environ['LOG_FILE'], "w")
    env_params = {
        "formatter_params": configs["formatter_params"], 
        "simulation_params": configs["simulation_params"], 
        "policy_params": configs["policy_params"], 
        "environment_params": configs["environment_params"]
    }
    alg_params = {
        "policy_params": configs["policy_params"],
        "critic_params": configs["critic_params"],
        "trainer_params": configs["trainer_params"],
        "buffer_params": configs["buffer_params"],
        **configs["autopilot_params"]
    }
    with mp.Manager() as manager:
        model_queue = manager.Queue(1)
        model_stop = manager.Event()
        data_queue = manager.Queue(configs["queue_size"])
        data_stop = manager.Event()
        env = mp.Process(target=environment.main, args=(model_queue, model_stop, data_queue, data_stop), kwargs=env_params)
        alg = mp.Process(target=algorithm.main, args=(model_queue, model_stop, data_queue, data_stop), kwargs=alg_params)
        env.start()
        alg.start()
        alg.join()
        env.join()
