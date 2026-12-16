from network import QNetwork
from replay_buffer import ReplayBuffer
from agent import DQNAgent
from training import main, parse_args

if __name__ == "__main__":
    main(parse_args())
