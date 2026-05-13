import simulation
import agent
import multiprocessing as mp
import sqlite3
import os
import torch
import logging
import random

mp.set_start_method('spawn', force=True)
logging.basicConfig(
    level=os.environ["LOG_LEVEL"], 
    filename=os.environ["LOG_FILE"],
    filemode='a',
    format='%(asctime)s, %(levelname)s, %(name)s (%(process)d): %(message)s'
)

logger = logging.getLogger('environment')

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
    def __init__(self, formatter_params, simulation_params, policy_params, database, source_tables, reference_table, weight_column, embedding_column, device_workers, device):
        # register parameters
        self.cursor = sqlite3.connect(database).cursor()
        self.source_tables = source_tables
        self.reference_table = reference_table
        self.weight_column = weight_column
        self.embedding_column = embedding_column
        self.formatter_params = formatter_params
        self.simulation_params = simulation_params

        # policy storage
        self.policy = agent.Policy(**policy_params).to(device)
        self.device = device

        # worker pool
        self.device_workers = device_workers
        self.workers = list()
    
    def fetch(self, model_queue, model_stop):
        if not model_stop.is_set():
            try:
                buffer = model_queue.get(block=False)
                data = torch.load(buffer, map_location=self.device, weights_only=True)
                self.policy.load_state_dict(data, strict=False)
                logger.info("policy obtained")
            except mp.queues.Empty:
                logger.debug("no policy update available")
        else:
            logger.debug("model queue has stopped")
    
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
                actions, logprobs = self.policy.sample(embeddings, states, masks)
            for worker, action, logprob in zip(workers, actions.cpu(), logprobs.cpu()):
                worker.apply((action, logprob))
                logger.debug(f"applied action to worker {worker.pid}")
        return available, unavailable
    
    def spawn(self, data_queue, device_workers):
        for device, slots in device_workers.items():
            self.cursor.execute(f"""
                SELECT molecules.serial, weights.{self.weight_column}
                FROM molecules
                JOIN weights ON weights.molecule = molecules.serial
            """)
            molecule_serials, molecule_weights = zip(*self.cursor.fetchall())
            source_tables = list(self.source_tables.keys())
            table_weights = list(self.source_tables.values())
            molecule_serials = random.choices(molecule_serials, weights=molecule_weights, k=slots)
            source_tables = random.choices(source_tables, weights=table_weights, k=slots)

            for molecule_serial, source_table in zip(molecule_serials, source_tables):
                self.cursor.execute(f"""
                    WITH
                        embedding AS (SELECT * FROM embeddings WHERE molecule = {molecule_serial}),
                        source AS (SELECT * FROM {source_table} WHERE molecule = {molecule_serial}),
                        reference AS (SELECT * FROM {self.reference_table} WHERE molecule = {molecule_serial})
                    SELECT source.serial, source.structure, reference.serial, reference.structure, embedding.{self.embedding_column}
                    FROM embedding
                    JOIN source ON embedding.molecule = source.molecule
                    JOIN reference ON embedding.molecule = reference.molecule
                    ORDER BY RANDOM()
                    LIMIT 1
                """)
                source_serial, source_structure, reference_serial, reference_structure, embedding_tensor = self.cursor.fetchone()
                params = {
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
                logger.info(f'instantiated simulation {worker.pid} on {device} with source {source_table}:{source_serial} and reference {self.reference_table}:{reference_serial}')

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
    
def main(model_queue, model_stop, data_queue, data_stop, formatter_params, simulation_params, policy_params, environment_params):
    logger.info('environment module loaded')
    environment = Environment(formatter_params, simulation_params, policy_params, **environment_params)
    environment.spawn(data_queue, environment.device_workers)
    while not data_stop.is_set():
        environment.fetch(model_queue, model_stop)
        available, unavailable = environment.update()
        logger.debug(f"worker status, available={available}, unavailable={unavailable}")
        device_workers = environment.join()
        if device_workers:
            environment.spawn(data_queue, device_workers)
            logger.info(f"simulations respawned, {', '.join(f'{k}={v}' for k, v in device_workers.items())} ")
        else:
            logger.debug("no simulations joined")
