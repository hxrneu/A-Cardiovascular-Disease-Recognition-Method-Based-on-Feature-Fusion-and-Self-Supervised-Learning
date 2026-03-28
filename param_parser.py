"""Parsing the parameters."""
import argparse

import torch

if torch.cuda.is_available():
    device = torch.device('cuda:1')
else:
    device = torch.device('cpu')

def parameter_parser():
    parser = argparse.ArgumentParser(description="Run Model.")
    parser.add_argument('--seed',
                        type=int,
                        default=42,
                        help='Random seed')
    parser.add_argument('--device',
                        type=str,
                        default=device,
                        help='')
    

    parser.add_argument('--batch_size',type=int,default=2,help='batch size')
    # parser.add_argument('--batch_size',type=int,default=4,help='batch size')
    parser.add_argument('--num_workers',type=int,default=0,help='num_workers')
    parser.add_argument('--lr',type=float,default=0.001,help='learning rate')
    # parser.add_argument('--lr',type=float,default=0.00001,help='learning rate')
    parser.add_argument('--lr_sh_rate',
                    type=int,
                    default=10,
                    help='number of steps to drop the lr')
    parser.add_argument('--epochs',type=int,default=40,help='epochs')

    parser.add_argument("--local_rank", type=int, default=1, help="number of cpu threads to use during batch generation")

    return parser.parse_args()
