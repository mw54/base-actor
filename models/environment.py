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
    def __init__(self, data_queue, pdb_file, ref_file, embedding, simulation_params):
        self.state_queue = mp.Queue(1)
        self.action_queue = mp.Queue(1)
        self.worker_stop = mp.Event()
        self.params = {"pdb_file": pdb_file, "ref_file": ref_file, "embedding": embedding, "simulation_params": simulation_params}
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
    def __init__(self, simulation_params, actor_params, database, source_tables, reference_table, enable_weights, embedding_column, num_workers, device):
        # register parameters
        self.cursor = sqlite3.connect(database).cursor()
        self.source_tables = source_tables
        self.reference_table = reference_table
        self.enable_weights = enable_weights
        self.embedding_column = embedding_column
        self.simulation_params = simulation_params
        self.num_workers = num_workers

        # actor storage
        self.actor = agent.Actor(**actor_params, stochastic=True).to(device)
        self.device = device

        # worker pool
        self.workers = list()
    
    def fetch(self, model_queue, model_stop):
        if not model_stop.is_set():
            try:
                buffer = model_queue.get(block=False)
                data = torch.load(buffer, map_location=self.device, weights_only=True)
                self.actor.load_state_dict(data, strict=False)
                logger.info("actor obtained")
            except mp.queues.Empty:
                logger.debug("no actor update available")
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
                actions, _, _ = self.actor(embeddings, states, masks)
            for worker, action in zip(workers, actions.cpu()):
                worker.apply(action)
                logger.debug(f"applied action to worker {worker.pid}")
        return available, unavailable
    
    def spawn(self, data_queue, num_instances):
        if self.enable_weights:
            self.cursor.execute("SELECT serial, weight FROM molecules")
            molecule_serials, weights = zip(*self.cursor.fetchall())
        else:
            self.cursor.execute("SELECT serial FROM molecules")
            molecule_serials, = zip(*self.cursor.fetchall())
            weights = None
        molecule_serials = random.choices(molecule_serials, weights=weights, k=num_instances)

        for molecule_serial in molecule_serials:
            source_table, = random.choices(list(self.source_tables.keys()), weights=list(self.source_tables.values()))
            self.cursor.execute(f"SELECT serial, structure FROM {source_table} WHERE molecule = ? ORDER BY RANDOM() LIMIT 1", (molecule_serial,))
            source_serial, pdb_file = self.cursor.fetchone()
            self.cursor.execute(f"SELECT serial, structure FROM {self.reference_table} WHERE molecule = ? ORDER BY RANDOM() LIMIT 1", (molecule_serial,))
            ref_serial, ref_file, = self.cursor.fetchone()
            self.cursor.execute(f"SELECT {self.embedding_column} FROM embeddings WHERE molecule = ?", (molecule_serial,))
            embedding, = self.cursor.fetchone()

            worker = Worker(data_queue, pdb_file, ref_file, embedding, self.simulation_params)
            worker.start()
            self.workers.append(worker)
            logger.info(f'instantiated simulation {worker.pid} with structure {source_table}:{source_serial} and reference {self.reference_table}:{ref_serial}')

    def join(self):
        num_joined = 0
        workers = list()
        for worker in self.workers:
            if worker.is_alive():
                workers.append(worker)
                logger.debug(f"{worker.pid} is alive")
            else:
                worker.join()
                num_joined += 1
                logger.debug(f"{worker.pid} has terminated")

        self.workers = workers     
        return num_joined
    
def main(model_queue, model_stop, data_queue, data_stop, environment_params):
    logger.info('environment module loaded')
    environment = Environment(**environment_params)
    environment.spawn(data_queue, environment.num_workers)
    while not data_stop.is_set():
        environment.fetch(model_queue, model_stop)
        available, unavailable = environment.update()
        logger.debug(f"worker status, available={available}, unavailable={unavailable}")
        num_joined = environment.join()
        if num_joined > 0:
            environment.spawn(data_queue, num_joined)
            logger.debug(f"respawned {num_joined} simulations")
        else:
            logger.debug("no simulations joined")
