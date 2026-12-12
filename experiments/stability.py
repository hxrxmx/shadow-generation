import csv
from itertools import combinations

import numpy as np
import torch

from compare import folders
from methods import extract_alpha, predictor
from shadows import read_scene
from studio import root


def consistency(maps):
    pairs = []
    for a,b in combinations(maps,2):
        pairs.append((a & b).sum()/max(1,(a | b).sum()))
    return np.mean(pairs)


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = root/'metrics'
    out.mkdir(exist_ok=True)
    with (out/'stability.csv').open('w', newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['method','set','scene','pair_iou'])
        for method in ('ddim', 'ddim-mean', 'flat-ddim'):
            predict = predictor(method, None, device)
            scores = []
            for split, pattern in [('real','*/input.png'), ('photos','*0/input.png')]:
                for path in sorted(folders[split].glob(pattern)):
                    image,mask = read_scene(path.parent)
                    shadows = []
                    for seed in range(5):
                        result = predict(image, mask, seed)
                        shadows.append(extract_alpha(image,result) > .05)
                    scores.append(consistency(shadows))
                    writer.writerow([method,split,path.parent.name,scores[-1]])
            print(method,len(scores),np.mean(scores))
