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
    level=os.environ["LOG_LEVEL"], 
    filename=os.environ["LOG_FILE"],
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
    def __init__(self, formatter_params, simulation_params, actor_params, critic_params, checkpoint, database, source_table, reference_table, embedding_column, device_workers, device):
        # register parameters
        self.cursor = sqlite3.connect(database).cursor()
        self.source_table = source_table
        self.reference_table = reference_table
        self.embedding_column = embedding_column
        self.formatter_params = formatter_params
        self.simulation_params = simulation_params
        

        # prepare data
        self.cursor.execute(f"SELECT serial FROM molecules;")
        self.molecule_serials = [v[0] for v in self.cursor.fetchall()]

        # load agent
        self.actor = agent.Actor(**actor_params).eval().to(device)
        self.critics = agent.Critics(**critic_params).eval().to(device)
        data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.actor.load_state_dict(data["actor"], strict=False)
        self.critics.load_state_dict(data["critics"], strict=False)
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
        while len(self.molecule_serials) > 0 and sum(device_workers.values()) > 0:
            molecule_serial = self.molecule_serials.pop()
            self.cursor.execute(f"""
                WITH
                    embedding AS (SELECT * FROM embeddings WHERE molecule = {molecule_serial}),
                    source AS (SELECT * FROM {self.source_table} WHERE molecule = {molecule_serial}),
                    reference AS (SELECT * FROM {self.reference_table} WHERE molecule = {molecule_serial})
                SELECT molecules.identifier, source.serial, source.structure, reference.structure, embedding.{self.embedding_column}
                FROM molecules
                JOIN embedding ON molecules.serial = embedding.molecule
                JOIN source ON molecules.serial = source.molecule
                JOIN reference ON molecules.serial = reference.molecule
                ORDER BY RANDOM()
                LIMIT 1
            """)
            molecule_identifier, source_serial, source_structure, reference_structure, embedding_tensor = self.cursor.fetchone()
            device, = random.choices(list(device_workers.keys()), list(device_workers.values()), k=1)
            params = {
                "identifier": f"{molecule_identifier}-{source_serial}",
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
    trajectories = dict()
    environment = Environment(formatter_params, simulation_params, actor_params, critic_params, checkpoint, **environment_params)
    with tqdm(total=len(environment.molecule_serials), desc="Test") as pbar, mp.Manager() as manager:
        data_queue = manager.Queue(queue_size)
        environment.spawn(data_queue, dict(environment.device_workers))
        logger.info("simulations spawned")
        while len(environment.workers) > 0:
            available, unavailable = environment.update()
            logger.debug(f"worker status, available={available}, unavailable={unavailable}")
            device_workers = environment.join()
            while not data_queue.empty():
                identifier, trajectory = data_queue.get()
                trajectories[identifier] = trajectory
            if device_workers:
                pbar.update(sum(device_workers.values()))
                environment.spawn(data_queue, device_workers)
    torch.save(trajectories, output_path)

if __name__ == "__main__":
    configs = json.load(open(sys.argv[1], "r"))
    open(os.environ['LOG_FILE'], "w")
    main(**configs)
