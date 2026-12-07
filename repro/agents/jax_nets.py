"""Pure-JAX network pieces for the RLPD and AWAC-r learners.

Parameters are plain pytrees (dicts/lists of arrays). The layouts mirror the
reference PyTorch modules so their weights can be copied 1:1 in parity tests:

* dense kernels are stored as (in, out), i.e. the transpose of torch.nn.Linear;
* ensemble kernels are (members, in, out) and biases/LayerNorm parameters are
  (members, 1, out), exactly as the PyTorch RLPD EnsembleCritic.

float32 matmuls run at full precision ("highest"); TF32 is disabled so the
numerics match the PyTorch reference (torch also disables TF32 matmuls).
"""
import math

import jax
import jax.numpy as jnp

jax.config.update('jax_default_matmul_precision', 'highest')

LOG_SQRT_2PI = math.log(math.sqrt(2 * math.pi))


# ---------------------------------------------------------------- initialisers
def xavier_uniform(key, shape):
    fan_in, fan_out = shape[-2], shape[-1]
    bound = math.sqrt(6.0 / (fan_in + fan_out))
    return jax.random.uniform(key, shape, jnp.float32, -bound, bound)


def uniform(key, shape, bound):
    return jax.random.uniform(key, shape, jnp.float32, -bound, bound)


# ------------------------------------------------------------------ plain MLPs
def init_dense_stack(key, sizes, kernel_init):
    """sizes=[in, h1, ..., out]; kernel_init(key, (in, out), layer_index)."""
    keys = jax.random.split(key, len(sizes) - 1)
    return [{'w': kernel_init(k, (a, b), i), 'b': jnp.zeros((b,), jnp.float32)}
            for i, (k, a, b) in enumerate(zip(keys, sizes[:-1], sizes[1:]))]


def dense(layer, x):
    return x @ layer['w'] + layer['b']


def relu_stack(layers, x):
    """ReLU after every layer (used for hidden stacks with activate_final=True)."""
    for layer in layers:
        x = jax.nn.relu(dense(layer, x))
    return x


# ------------------------------------------------------- RLPD ensemble critic
def init_ensemble_critic(key, members, input_dim, hidden, initial_scale, initial_bias):
    sizes = [input_dim] + list(hidden) + [1]
    keys = jax.random.split(key, len(sizes) - 1)
    params = {'w': [], 'b': [], 'scale': [], 'offset': []}
    for i, (k, a, b) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        params['w'].append(xavier_uniform(k, (members, a, b)))
        params['b'].append(jnp.zeros((members, 1, b), jnp.float32))
        if i < len(sizes) - 2:
            params['scale'].append(jnp.full((members, 1, b), initial_scale, jnp.float32))
            params['offset'].append(jnp.full((members, 1, b), initial_bias, jnp.float32))
    return params


def layer_norm(x, scale, offset, epsilon):
    mean = x.mean(-1, keepdims=True)
    variance = jnp.square(x - mean).mean(-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(variance + epsilon) * scale + offset


def ensemble_critic(params, state, action, epsilon):
    """Dense -> LayerNorm -> ReLU per hidden layer; returns (members, batch)."""
    x = jnp.concatenate([state, action], -1)
    last = len(params['w']) - 1
    for i in range(last + 1):
        x = (jnp.einsum('bi,nio->nbo', x, params['w'][i]) if i == 0
             else jnp.einsum('nbi,nio->nbo', x, params['w'][i])) + params['b'][i]
        if i < last:
            x = jax.nn.relu(layer_norm(x, params['scale'][i], params['offset'][i], epsilon))
    return x[..., 0]


def select_members(params, indices):
    return jax.tree_util.tree_map(lambda leaf: leaf[indices], params)


# ------------------------------------------------- RLPD tanh-Gaussian actor
def init_tanh_gaussian(key, input_dim, hidden, action_dim):
    k_body, k_mean, k_std = jax.random.split(key, 3)
    xavier = lambda k, shape, i: xavier_uniform(k, shape)
    return {'body': init_dense_stack(k_body, [input_dim] + list(hidden), xavier),
            'mean': init_dense_stack(k_mean, [hidden[-1], action_dim], xavier)[0],
            'log_std': init_dense_stack(k_std, [hidden[-1], action_dim], xavier)[0]}


def tanh_gaussian_moments(params, x, log_std_min, log_std_max):
    features = relu_stack(params['body'], x)
    mean = dense(params['mean'], features)
    log_std = jnp.clip(dense(params['log_std'], features), log_std_min, log_std_max)
    return mean, log_std


def tanh_gaussian_sample(mean, log_std, noise):
    """Reparameterised tanh(N(mean, std)) sample and its log-density.

    Same expressions as the PyTorch reference: Normal.log_prob of the
    pre-squash value minus the numerically stable tanh log-Jacobian
    2*(log 2 - z - softplus(-2z)) (also the official RLPD/TFP bijector form).
    """
    std = jnp.exp(log_std)
    z = mean + noise * std
    normal = -jnp.square(z - mean) / (2 * jnp.square(std)) - jnp.log(std) - LOG_SQRT_2PI
    log_prob = (normal - 2 * (math.log(2.0) - z - jax.nn.softplus(-2 * z))).sum(-1)
    return jnp.tanh(z), log_prob


# ------------------------------------------------------ AWAC (RLKit) networks
def init_rlkit_mlp(key, sizes, head_width):
    """RLKit fanin_init: hidden weights U(+-1/sqrt(rows of the torch weight)).

    torch.nn.Linear stores weights as (out, in); the RLKit initialiser uses the
    first dimension (= out features). Output layer is U(+-head_width); biases 0.
    """
    last = len(sizes) - 2

    def kernel(k, shape, i):
        bound = head_width if i == last else 1.0 / math.sqrt(shape[1])
        return uniform(k, shape, bound)
    return init_dense_stack(key, sizes, kernel)


def rlkit_mlp(layers, x):
    for layer in layers[:-1]:
        x = jax.nn.relu(dense(layer, x))
    return dense(layers[-1], x)


def init_awac_policy(key, input_dim, hidden, action_dim, head_width, std_logits_initial):
    return {'net': init_rlkit_mlp(key, [input_dim] + list(hidden) + [action_dim], head_width),
            'std_logits': jnp.full((action_dim,), std_logits_initial, jnp.float32)}


def awac_policy_moments(params, x, log_std_min, log_std_max):
    mean = jnp.tanh(rlkit_mlp(params['net'], x))
    log_std = log_std_min + (log_std_max - log_std_min) * jax.nn.sigmoid(params['std_logits'])
    return mean, jnp.broadcast_to(log_std, mean.shape)


def gaussian_log_prob(mean, log_std, value):
    """Independent Normal log-density summed over action dimensions (torch formula)."""
    std = jnp.exp(log_std)
    return (-jnp.square(value - mean) / (2 * jnp.square(std)) - jnp.log(std) - LOG_SQRT_2PI).sum(-1)


def init_twin_rlkit_critic(key, input_dim, hidden, head_width):
    k1, k2 = jax.random.split(key)
    sizes = [input_dim] + list(hidden) + [1]
    q1, q2 = init_rlkit_mlp(k1, sizes, head_width), init_rlkit_mlp(k2, sizes, head_width)
    # Stack the two independent critics along a leading member axis.
    return jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), q1, q2)


def twin_critic(params, state, action):
    """Returns (2, batch). Each member is an independent RLKit MLP."""
    x = jnp.concatenate([state, action], -1)
    return jax.vmap(lambda p: rlkit_mlp(p, x)[..., 0])(params)


# ------------------------------------------------------------------- helpers
def polyak(source, target, tau):
    return jax.tree_util.tree_map(lambda s, t: tau * s + (1 - tau) * t, source, target)


def global_norm(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.sqrt(sum(jnp.sum(jnp.square(leaf)) for leaf in leaves))


def q_statistics(prefix, values):
    return {prefix + '_mean': values.mean(), prefix + '_std': values.std(),
            prefix + '_min': values.min(), prefix + '_max': values.max()}
