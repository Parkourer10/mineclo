import torch as th
import torch
import numpy as np
import pickle
from argparse import ArgumentParser
import pickle
from inverse_dynamics_model import IDMAgent

# IDM-specific: define your action keys (should match your data)
RELEVANT_KEYS = [
    "attack", "back", "drop", "forward", "hotbar.1", "hotbar.2", "hotbar.3", "hotbar.4", "hotbar.5",
    "hotbar.6", "hotbar.7", "hotbar.8", "hotbar.9", "inventory", "jump", "left", "pickItem", "right", "sneak",
    "sprint", "swapHands", "use"
]
class DataLoader:
    def __init__(self, npy_path, batch_size=8, n_epochs=1):
        self.data = np.load(npy_path, allow_pickle=True)
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.indices = np.arange(len(self.data))
        self.current_epoch = 0
        self.ptr = 0

    def __iter__(self):
        self.current_epoch = 0
        self.ptr = 0
        np.random.shuffle(self.indices)
        return self

    def __next__(self):
        if self.ptr >= len(self.data):
            self.current_epoch += 1
            if self.current_epoch >= self.n_epochs:
                raise StopIteration()
            self.ptr = 0
            np.random.shuffle(self.indices)
        batch_indices = self.indices[self.ptr:self.ptr+self.batch_size]
        batch = [self.data[i] for i in batch_indices]
        self.ptr += self.batch_size

        obs_t = np.stack([item["obs_t"] for item in batch])
        obs_tp1 = np.stack([item["obs_tp1"] for item in batch])
        buttons = np.stack([item["buttons"] for item in batch])
        camera = np.stack([item["camera"] for item in batch])  # [batch, 2]
        # Expand camera to [batch, time=2, 2] by repeating along time axis if needed
        camera = np.repeat(camera[:, None, :], 2, axis=1)  # [batch, 2, 2]
        return obs_t, obs_tp1, (buttons, camera)

def train_idm(idm_model, npy_data, batch_size=8, n_epochs=1, lr=1e-4):
    data_loader = DataLoader(npy_data, batch_size=batch_size, n_epochs=n_epochs)
    optimizer = th.optim.Adam(idm_model.policy.parameters(), lr=lr)
    loss_fn = th.nn.CrossEntropyLoss()

    idm_model.policy.train()
    for batch_idx, (obs_t, obs_tp1, (buttons, camera)) in enumerate(data_loader):
        obs_t = th.from_numpy(obs_t).float()
        obs_tp1 = th.from_numpy(obs_tp1).float()
        buttons = th.from_numpy(buttons).long()
        camera = th.from_numpy(camera).float()  # or .long() if quantized

        # Stack obs_t and obs_tp1 along time axis
        img = th.stack([obs_t, obs_tp1], dim=1)  # shape: (batch, time=2, H, W, C)
        obs = {"img": img}
        first = th.zeros((img.shape[0], img.shape[1]), dtype=th.bool)
        first=th.tensor(first, dtype=th.bool)  # or th.zeros((batch_size, 2), dtype=th.bool)
        state_in = idm_model.policy.initial_state(img.shape[0])

        pred_actions, _ = idm_model.policy(obs, first, state_in)

        # Unpack properly:
        pi_logits, _, _ = pred_actions
        pred_buttons = pi_logits["buttons"]
        pred_camera = pi_logits["camera"]

        # If pred_buttons is [batch, time, num_buttons, 2], and the last dim is logits for [off, on]:
        # Use the logits for "on" (index 1)
        pred_buttons = pred_buttons[..., 1]  # shape: [batch, time, num_buttons]

        # Make sure buttons is [batch, time, num_buttons]
        # If buttons is [batch, 23], and time=2, you may need to reshape or split it
        if buttons.shape[1] == 23 and pred_buttons.shape[2] == 20:
            # You need to select only the relevant buttons, or fix your data processing
            # For now, let's assume you want the first 20 buttons
            buttons = buttons[:, :20]
            buttons = buttons.unsqueeze(1).expand(-1, pred_buttons.shape[1], -1)  # [batch, time, num_buttons]

        # Now compute BCE loss
        bce_loss = torch.nn.BCEWithLogitsLoss()
        loss_buttons = bce_loss(pred_buttons, buttons.float())

        print("pred_camera.shape:", pred_camera.shape)
        print("camera.shape:", camera.shape)

        # If pred_camera is (batch, time, 2, num_camera_classes) and camera is (batch, time, 2)
        # If camera is actually [batch, time, 2]:
        loss_camera = loss_fn(
            pred_camera.reshape(-1, pred_camera.shape[-1]),  # (batch*time*2, 11)
            camera.reshape(-1).long()                        # (batch*time*2,)
        )
        loss = loss_buttons + loss_camera

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch_idx % 100 == 0:
            print(f"Batch {batch_idx}: loss={loss.item():.4f}")

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--npy-data", type=str, required=True, help="Path to .npy file for IDM training")
    parser.add_argument("--idm-model", type=str, required=True, help="Path to IDM model .model file")
    parser.add_argument("--idm-weights", type=str, required=True, help="Path to IDM model .weights file")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    with open(args.idm_model, "rb") as f:
        model_kwargs = pickle.load(f)

    idm_net_kwargs = model_kwargs["model"]["args"]["net"]["args"]
    pi_head_kwargs = model_kwargs["model"]["args"]["pi_head_opts"]

    idm_model = IDMAgent(idm_net_kwargs, pi_head_kwargs)
    idm_model.load_weights(args.idm_weights)

    train_idm(idm_model, args.npy_data, batch_size=args.batch_size, n_epochs=args.epochs)
    th.save(idm_model.policy.state_dict(), "idm_trained.weights")