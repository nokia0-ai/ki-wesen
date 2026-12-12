#!/usr/bin/env python3
"""
Wesen KI-Server
Einfaches Q-Learning für das Wesen.
"""

import asyncio
import json
import random
from collections import defaultdict
import websockets
from websockets.server import serve

ACTIONS = ['up', 'down', 'left', 'right', 'dig', 'build', 'wait']

class QLearningAgent:
    def __init__(self, learning_rate=0.18, discount=0.92, epsilon=0.40):
        self.q = defaultdict(lambda: defaultdict(float))
        self.lr = learning_rate
        self.gamma = discount
        self.epsilon = epsilon
        self.last_state = None
        self.last_action = None
        self.pending_reward = None
        self.steps = 0
        self.total_reward = 0.0

    def _state_key(self, vision, x, y):
        flat = []
        for row in vision:
            for v in row:
                flat.append(str(int(v)))
        return f"{x//3}_{y//3}|" + "".join(flat)

    def choose_action(self, vision, x, y, learning=True):
        state = self._state_key(vision, x, y)

        if self.pending_reward is not None and self.last_state is not None and self.last_action is not None:
            self._update(self.last_state, self.last_action, self.pending_reward, state)
            self.pending_reward = None

        self.last_state = state

        if learning and random.random() < self.epsilon:
            action = random.choice(ACTIONS)
        else:
            q_values = self.q[state]
            if not q_values:
                action = random.choice(ACTIONS)
            else:
                action = max(ACTIONS, key=lambda a: q_values.get(a, 0.0))

        self.last_action = action
        self.steps += 1

        if self.steps % 150 == 0 and self.epsilon > 0.07:
            self.epsilon = max(0.07, self.epsilon * 0.93)
            print(f"[KI] Schritt {self.steps} | Epsilon: {self.epsilon:.3f} | States: {len(self.q)}")

        return action

    def receive_reward(self, reward):
        self.pending_reward = reward
        self.total_reward += reward

    def _update(self, state, action, reward, next_state):
        old_q = self.q[state][action]
        future = max((self.q[next_state][a] for a in ACTIONS), default=0.0)
        new_q = old_q + self.lr * (reward + self.gamma * future - old_q)
        self.q[state][action] = new_q


agent = QLearningAgent()

async def handler(websocket):
    print("[Server] Client verbunden")
    try:
        async for message in websocket:
            data = json.loads(message)

            if data["type"] == "state":
                vision = data["vision"]
                x = data["x"]
                y = data["y"]
                learning = data.get("learning", True)

                action = agent.choose_action(vision, x, y, learning=learning)

                await websocket.send(json.dumps({
                    "action": action
                }))

            elif data["type"] == "reward":
                reward = float(data["reward"])
                agent.receive_reward(reward)

                if agent.steps % 100 == 0:
                    print(f"[KI] Schritte: {agent.steps} | Gesamt-Belohnung: {agent.total_reward:.1f}")

    except websockets.exceptions.ConnectionClosed:
        print("[Server] Client getrennt")
    except Exception as e:
        print(f"[Server] Fehler: {e}")


async def main():
    print("====================================")
    print("  Wesen KI-Server")
    print("  ws://localhost:8765")
    print("====================================")
    async with serve(handler, "localhost", 8765, ping_interval=30):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
