import jax
import jax.numpy as jnp

print(f"JAX version: {jax.__version__}")
print(f"JAXlib version: {jax.lib.__version__}")

# Get and print available devices
devices = jax.devices()
print(f"Available devices: {devices}")

# Get and print the default backend (which indicates the default device type)
default_backend = jax.default_backend()
print(f"Default backend: {default_backend}")

try:
    # Try to perform an operation on GPU if available
    gpu_devices = [d for d in devices if d.platform == 'gpu']
    if gpu_devices:
        # Perform operation on the first detected GPU
        with jax.default_device(gpu_devices[0]):
            x = jnp.ones(10)
            y = jnp.ones(10)
            z = x + y
            print(f"Simple JAX operation successful on GPU: {z} (Device: {jax.default_device()})")
    else:
        print("No GPU devices found. Performing operation on CPU.")
        x = jnp.ones(10)
        y = jnp.ones(10)
        z = x + y
        print(f"Simple JAX operation successful on CPU: {z} (Device: {jax.default_device()})")

except Exception as e:
    print(f"Error during JAX operation: {e}")