import simulation
import agent
import multiprocessing as mp
import sqlite3
import os
import random
import sys
import json
import torch
import logging
from tqdm import tqdm

mp.set_start_method('spawn', force=True)
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", logging.INFO), 
    filename=os.environ.get('LOG_FILE', "/dev/null"),
    filemode='a',
    format='%(asctime)s, %(levelname)s, %(name)s (%(process)d): %(message)s'
)

logger = logging.getLogger('trajectory')

class Worker(mp.Process):
    def __init__(self, data_queue, params):
        self.state_queue = mp.Queue(1)
        self.action_queue = mp.Queue(1)
        self.worker_stop = mp.Event()
        self.params = params
        super().__init__(target=simulation.main, args=(self.state_queue, self.action_queue, data_queue, self.worker_stop), kwargs=self.params, daemon=True)

    def apply(self, action):
        self.action_queue.put(action)

    def observe(self, timeout=0.1):
        if self.worker_stop.is_set():
            self.terminate()
            raise StopIteration("worker has stopped")
        else:
            return self.state_queue.get(timeout=timeout)
    
class Environment:
    def __init__(self, formatter_params, simulation_params, actor_params, critic_params, checkpoint, database_db, embedding_type, source_type, reference_type, device_workers, device):
        # register parameters
        self.cursor = sqlite3.connect(database_db).cursor()
        self.formatter_params = formatter_params
        self.simulation_params = simulation_params
        
        # prepare data
        self.cursor.execute(f"""
            WITH
                embedding AS (SELECT * FROM embeddings WHERE type = ?),
                source AS (SELECT * FROM structures WHERE type = ?),
                reference AS (SELECT * FROM structures WHERE type = ?)
            SELECT molecules.serial, source.serial, embedding.serial, source.structure, reference.structure, embedding.embedding
            FROM molecules
            JOIN embedding on molecules.serial = embedding.molecule
            JOIN source ON molecules.serial = source.molecule
            JOIN reference ON molecules.serial = reference.molecule
        """, (embedding_type, source_type, reference_type))
        self.queue = self.cursor.fetchall()

        # load agent
        self.actor = agent.Actor(**actor_params).eval().to(device)
        self.critics = agent.Critics(**critic_params).eval().to(device)
        data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.actor.load_state_dict(data["actor"])
        self.critics.load_state_dict(data["critics"])
        self.device = device

        # worker pool
        self.workers = list()
        self.device_workers = device_workers
        
    def update(self, timeout=0.1):
        available = 0
        unavailable = 0
        workers = list()
        data = list()
        for worker in self.workers:
            try:
                data.append(worker.observe(timeout=timeout))
                workers.append(worker)
                available += 1
                logger.debug(f"obtained state from worker {worker.pid}")
            except mp.queues.Empty:
                unavailable += 1
                logger.debug(f'no state available from {worker.pid}')
            except StopIteration:
                unavailable += 1
                logger.debug(f'worker {worker.pid} has stopped')
        if available > 0:
            with torch.no_grad():
                embeddings, states, masks = [torch.stack(x).to(self.device) for x in zip(*data)]
                actions = self.actor(embeddings, states, masks, stochastic=False)
                values = self.critics(embeddings, states, actions, masks)
            for worker, action, value in zip(workers, actions.cpu(), values.cpu()):
                worker.apply((action, value))
                logger.debug(f"applied action to worker {worker.pid}")
        return available, unavailable
    
    def spawn(self, data_queue, device_workers):
        while len(self.queue) > 0 and sum(device_workers.values()) > 0:
            molecule_serial, source_serial, embedding_serial, source_structure, reference_structure, embedding_tensor = self.queue.pop()
            device, = random.choices(list(device_workers.keys()), list(device_workers.values()), k=1)
            params = {
                "molecule_serial": molecule_serial,
                "source_serial": source_serial,
                "embedding_serial": embedding_serial,
                "source_structure": source_structure,
                "reference_structure": reference_structure,
                "embedding_tensor": embedding_tensor,
                "device": device,
                "formatter_params": self.formatter_params,
                "simulation_params": self.simulation_params
            }
            worker = Worker(data_queue, params)
            worker.start()
            self.workers.append(worker)
            device_workers[device] -= 1

    def join(self):
        device_workers = dict()
        workers = list()
        for worker in self.workers:
            if worker.is_alive():
                workers.append(worker)
                logger.debug(f"{worker.pid} is alive")
            else:
                worker.join()
                device = worker.params["device"]
                if device in device_workers:
                    device_workers[device] += 1
                else:
                    device_workers[device] = 1
                logger.debug(f"{worker.pid} has terminated")
        self.workers = workers     
        return device_workers

def main(queue_size, output_path, checkpoint, formatter_params, simulation_params, actor_params, critic_params, environment_params):
    trajectories = list()
    environment = Environment(formatter_params, simulation_params, actor_params, critic_params, checkpoint, **environment_params)
    with tqdm(total=len(environment.queue), desc="Test") as pbar, mp.Manager() as manager:
        data_queue = manager.Queue(queue_size)
        environment.spawn(data_queue, dict(environment.device_workers))
        logger.info("simulations spawned")
        while len(environment.workers) > 0:
            available, unavailable = environment.update()
            logger.debug(f"worker status, available={available}, unavailable={unavailable}")
            device_workers = environment.join()
            while not data_queue.empty():
                trajectory = data_queue.get()
                trajectories.append(trajectory)
            if device_workers:
                pbar.update(sum(device_workers.values()))
                environment.spawn(data_queue, device_workers)
    torch.save(trajectories, output_path)

if __name__ == "__main__":
    configs = json.load(open(sys.argv[1], "r"))
    main(**configs)
