from .space import Space
import numpy as np
from gym_min import Env, Box
from .binCreator import RandomBoxCreator, LoadBoxCreator, BoxCreator
import torch
import random

# density 피처 정규화 상수. 우리 분포 최대 density = 6.0kg / (0.17*0.17*0.13 m^3) ≈ 1597.
# 신경망 입력은 원본 PCT처럼 ~[0,1] 스케일이어야 안정적. 안정성 판정(calculated_impact)은
# 무게중심(CoM) 기반이라 모든 질량을 같은 상수로 나눠도 결과 불변 → 물리 안전.
_DENSITY_NORM = 1600.0

class PackingContinuous(Env):
    def __init__(self,
                 setting,
                 container_size=(10, 10, 10),
                 item_set=None, data_name=None, load_test_data=False,
                 internal_node_holder=80, leaf_node_holder=50, next_holder=1, shuffle=False,
                 sample_from_distribution = True,
                 sample_left_bound = 0.1,
                 sample_right_bound = 0.5,
                 **kwags):

        self.internal_node_holder = internal_node_holder
        self.leaf_node_holder = leaf_node_holder
        self.next_holder = next_holder

        self.shuffle = shuffle
        self.bin_size = container_size
        if sample_from_distribution:
            self.size_minimum = sample_left_bound
            self.sample_left_bound = sample_left_bound
            self.sample_right_bound = sample_right_bound
        else: self.size_minimum = np.min(np.array(item_set))
        self.setting = setting
        self.item_set = item_set
        if self.setting == 2: self.orientation = 6
        else: self.orientation = 2

        # The class that maintains the contents of the bin.
        self.space = Space(*self.bin_size, self.size_minimum, self.internal_node_holder)

        # Generator for train/test data
        if not load_test_data:
            assert item_set is not None
            self.box_creator = RandomBoxCreator(item_set)
            assert isinstance(self.box_creator, BoxCreator)

        self.sample_from_distribution = sample_from_distribution
        if load_test_data:
            self.box_creator = LoadBoxCreator(data_name)

        self.test = load_test_data
        self.observation_space = Box(low=0.0, high=self.space.height,
                                     shape=((self.internal_node_holder + self.leaf_node_holder + self.next_holder) * 9,))
        self.action_space = Box(low=0, high=1, shape=(1,))  # 실제 액션은 잎 인덱스(수동 처리), shape만 필요
        self.next_box_vec = np.zeros((self.next_holder, 9))

        self.LNES = 'EMS'  # Leaf Node Expansion Schemes: EMS

    def seed(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            random.seed(seed)
            self.SEED = seed
        return [seed]

    # Calculate space utilization inside a bin.
    def get_box_ratio(self):
        coming_box = self.next_box
        return (coming_box[0] * coming_box[1] * coming_box[2]) / (self.space.plain_size[0] * self.space.plain_size[1] * self.space.plain_size[2])

    def reset(self):
        self.box_creator.reset()
        self.packed = []
        self.space.reset()
        self.box_creator.generate_box_size()
        cur_observation = self.cur_observation()
        return cur_observation

    # Count and return all PCT nodes.
    def cur_observation(self):
        boxes = []
        leaf_nodes = []
        self.next_box = self.gen_next_box()
        self.next_box = [round(self.next_box[0], 3), round(self.next_box[1], 3), round(self.next_box[2], 3)]
        # density = mass / volume.  PCT Box.mass = x*y*z*density = mass (정확 일치).
        # 우리 분포는 박스별 실제 질량을 self.our_next_mass 에 담음 → 안정성 판정에 반영.
        if self.setting < 3:
            self.next_den = 1
        else:
            mass = getattr(self, "our_next_mass", None)
            if mass is not None:
                vol = max(self.next_box[0] * self.next_box[1] * self.next_box[2], 1e-9)
                # /_DENSITY_NORM: 입력 피처를 ~[0,1]로. CoM 안정성 판정은 scale-invariant라 불변.
                self.next_den = (mass / vol) / _DENSITY_NORM
            else:
                self.next_den = np.random.random()
                while self.next_den == 0:
                    self.next_den = np.random.random()

        boxes.append(self.space.box_vec)
        leaf_nodes.append(self.get_possible_position())

        next_box = sorted(list(self.next_box))
        self.next_box_vec[:, 3:6] = next_box
        self.next_box_vec[:, 0] = self.next_den
        self.next_box_vec[:, -1] = 1
        return np.reshape(np.concatenate((*boxes, *leaf_nodes, self.next_box_vec)), (-1))

    # Generate the next item to be placed.
    def gen_next_box(self):
        # ===== CJ 챌린지 분포 (연속 균등 + floor 절삭) =====================
        # L~U(170,320)mm, W~U(170,320)mm, H~U(130,260)mm, 질량~U(0.5,6.0)kg.
        # 길이 1mm·질량 0.1kg floor. int()가 양수에서 floor 역할.
        # 질량은 self.our_next_mass 에 저장 → cur_observation에서 density로 변환.
        if self.sample_from_distribution and not self.test:
            L = int(np.random.uniform(170, 320 + 1)) / 1000.0   # +1: 상한 320 포함
            W = int(np.random.uniform(170, 320 + 1)) / 1000.0
            H = int(np.random.uniform(130, 260 + 1)) / 1000.0
            self.our_next_mass = int(np.random.uniform(5, 60 + 1)) / 10.0  # 0.5~6.0kg
            next_box = (round(L, 3), round(W, 3), round(H, 3))
        else:
            next_box = self.box_creator.preview(1)[0]
            # 로드 데이터가 (L,W,H,mass) 4-튜플이면 질량 분리
            if len(next_box) >= 4:
                self.our_next_mass = float(next_box[3])
                next_box = tuple(next_box[:3])
            else:
                self.our_next_mass = None
        return next_box

    # Detect potential leaf nodes and check their feasibility.
    def get_possible_position(self):
        if   self.LNES == 'EMS':
            allPostion = self.space.EMSPoint(self.next_box, self.setting)
        elif self.LNES == 'EV':
            allPostion = self.space.EventPoint(self.next_box, self.setting)
        else:
            assert False, 'Wrong LNES'

        if self.shuffle:
            np.random.shuffle(allPostion)

        leaf_node_idx = 0
        leaf_node_vec = np.zeros((self.leaf_node_holder, 9))
        tmp_list = []

        for position in allPostion:
            xs, ys, zs, xe, ye, ze = position
            x = xe - xs
            y = ye - ys
            z = ze - zs

            if self.space.drop_box_virtual([x, y, z], (xs, ys), False, self.next_den, self.setting):
                tmp_list.append([xs, ys, zs, xe, ye, self.bin_size[2], 0, 0, 1])
                leaf_node_idx += 1

            if leaf_node_idx >= self.leaf_node_holder: break

        if len(tmp_list) != 0:
            leaf_node_vec[0:len(tmp_list)] = np.array(tmp_list)

        return leaf_node_vec

    # Convert the selected leaf node to the placement of the current item.
    def LeafNode2Action(self, leaf_node):
        if np.sum(leaf_node[0:6]) == 0: return (0, 0, 0), self.next_box
        x = round(leaf_node[3] - leaf_node[0], 6)
        y = round(leaf_node[4] - leaf_node[1], 6)
        record = [0,1,2]
        for r in record:
            if abs(x - self.next_box[r]) < 1e-6:
                record.remove(r)
                break
        for r in record:
            if abs(y - self.next_box[r]) < 1e-6:
                record.remove(r)
                break
        z = self.next_box[record[0]]
        action = (0, leaf_node[0], leaf_node[1])
        next_box = (x, y, z)
        return action, next_box

    def step(self, action):
        if len(action) != 3: action, next_box = self.LeafNode2Action(action)
        else: next_box = self.next_box

        idx = [round(action[1], 6), round(action[2], 6)]
        bin_index = 0
        rotation_flag = action[0]
        succeeded = self.space.drop_box(next_box, idx, rotation_flag, self.next_den, self.setting)

        if not succeeded:
            reward = 0.0
            done = True
            info = {'counter': len(self.space.boxes), 'ratio': self.space.get_ratio(),
                    'reward': self.space.get_ratio() * 10}
            return self.cur_observation(), reward, done, info

        ################################################
        ############# cal leaf nodes here ##############
        ################################################
        packed_box = self.space.boxes[-1]

        if  self.LNES == 'EMS':
            self.space.GENEMS([packed_box.lx, packed_box.ly, packed_box.lz,
                                       round(packed_box.lx + packed_box.x, 6),
                                       round(packed_box.ly + packed_box.y, 6),
                                       round(packed_box.lz + packed_box.z, 6)])

        self.packed.append(
            [packed_box.x, packed_box.y, packed_box.z, packed_box.lx, packed_box.ly, packed_box.lz, bin_index])

        box_ratio = self.get_box_ratio()
        self.box_creator.drop_box()  # remove current box from the list
        self.box_creator.generate_box_size()  # add a new box to the list
        reward = box_ratio * 10

        done = False
        info = dict()
        info['counter'] = len(self.space.boxes)
        return self.cur_observation(), reward, done, info

