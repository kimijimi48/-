"""
gym 제거용 최소 shim.
이 레포가 실제로 쓰는 gym API만 대체한다 (gym/gymnasium 설치 불필요).
- Box: observation/action space (shape/dtype만 쓰임)
- Env: 패킹 환경 베이스
- Wrapper: Monitor 등 래퍼 베이스 (env 속성 위임)
"""
import numpy as np


class Box:
    """gym.spaces.Box 대체 — shape/dtype/low/high만 보유."""
    def __init__(self, low=0.0, high=1.0, shape=None, dtype=np.float32):
        self.low = low
        self.high = high
        self.shape = tuple(shape) if shape is not None else None
        self.dtype = np.dtype(dtype)   # gym과 동일하게 dtype '인스턴스'(.type 속성 보유)


class Env:
    """gym.Env 대체."""
    metadata = {}
    spec = None
    observation_space = None
    action_space = None

    def seed(self, seed=None):
        return [seed]

    def reset(self):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError

    def render(self, *a, **k):
        pass

    def close(self):
        pass


class Wrapper(Env):
    """gym.Wrapper 대체 — 누락 속성은 내부 env로 위임."""
    def __init__(self, env):
        self.env = env
        self.observation_space = getattr(env, "observation_space", None)
        self.action_space = getattr(env, "action_space", None)
        self.spec = getattr(env, "spec", None)
        self.metadata = getattr(env, "metadata", {})

    def __getattr__(self, name):
        # 명시 속성에 없으면 내부 env에서 찾음 (무한재귀 방지: env는 위에서 set)
        return getattr(self.env, name)

    def step(self, action):
        return self.env.step(action)

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def close(self):
        return self.env.close()
