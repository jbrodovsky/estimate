# States made of blocks

A filter for navigation has a state of position, velocity and attitude, and then whatever its sensors need: biases,
scale errors, a clock, the wind. `estimate::blocks` puts such a state together from parts. Each part is a manifold of
its own with a name, and the program chooses which parts there are. Sizes are fixed at compile time, and nothing
allocates.

$$
(x_1, x_2) \boxplus \begin{bmatrix} \delta_1 \\ \delta_2 \end{bmatrix}
  = (x_1 \boxplus \delta_1,\; x_2 \boxplus \delta_2)
$$

The filters don't know about blocks. A state of blocks is a [`Manifold`](manifolds.md) like any other, and gives the
same bits as the same state written by hand.

## Adding a block to a filter

A cart moves on a rail, with an accelerometer on it and a sensor for its position. Its motion gets a name, and the
name says what the components are:

```rust
--8<-- "estimate/tests/blocks_guide.rs:labels"
```

The first filter knows only the motion. A `BaseProcess` says how the motion moves. It is given the whole state:

```rust
--8<-- "estimate/tests/blocks_guide.rs:before"
```

This accelerometer reads 0.2 m/s² at rest, and the filter follows it: after a minute it puts the resting cart
elsewhere. So the bias becomes a block. The state, the process and the start each get one part more, and the motion
takes the bias off:

```rust
--8<-- "estimate/tests/blocks_guide.rs:after"
```

Now the filter finds the 0.2 m/s² and keeps the cart where it is.

A block that is joined on behind the others leaves their places in the error vector as they were:
`Joined<Joined<A, B>, C>` has `A` and `B` where `Joined<A, B>` has them.

## How a block moves

A block beside the base moves by itself, whatever the rest does. These processes are built in, and are exact for any
time step:

| Process | Step | For example |
|---|---|---|
| `Constant` | $x_{k+1} = x_k$ | a lever arm |
| `RandomWalk` | $x_{k+1} = x_k \boxplus w_k$, with a variance that grows by $q$ each second | the bias of a gyroscope |
| `GaussMarkov` | $x_{k+1} = e^{-\Delta t/\tau} x_k + w_k$, with the deviation $\sigma$ in the long run | the wind |

For another one, implement `BlockProcess`. It takes a transition and a noise. A block that depends on another one, such as a
clock's bias on its drift, forms one block with it, or belongs to the base.

A process carries the label of its block, as in `Block::<GyroscopeBias, _>::new(walk)`. Giving the noise of the
gyroscope to the accelerometer does not compile.

## Blocks that count but aren't estimated

Some errors are known to be there and can't be found from the measurements: a lever arm that was measured with a ruler, a
scale error on a flight without turns. Estimating them makes a filter slow and can make it wrong. Leaving them out makes
it too sure of itself. A Schmidt-Kalman filter does the third thing. It *considers* them: their uncertainty enters the gain of the
other states, and an update leaves their estimate and their own covariance as they are.

`covariance::Considered` wraps the covariance of a filter and says which states are treated so:

```rust
--8<-- "estimate/tests/blocks_guide.rs:considered"
```

It works with the `KalmanFilter` and the `UnscentedKalmanFilter`. With no state marked, the results are the same bits as
without it. The choice is made at run time, so a block can be considered until the vehicle turns and estimated from then on:
make the filter again from its mean and `covariance.estimating(&rows)`.

A considered state gets no surer with time, and neither does what depends on it. That is the point, and also the price: where the
measurements do tell a bias apart, estimating it gives the better filter.

## Jacobians

Without one, the base gets its Jacobian by central differences. Written by hand, it is set one block at a time, so it
doesn't mention where in the state a block is:

```rust
--8<-- "estimate/tests/blocks_guide.rs:jacobian"
```

Blocks that the model doesn't use keep exact zeros, and the filters skip those. So a block costs what the same rows cost
in a state written by hand, plus the copying of its parts.

## What is in a state

`Layout` lists the blocks at run time, for reports and for checks:

```rust
--8<-- "estimate/tests/blocks_guide.rs:layout"
```

```text
0: motion, position (m)
1: motion, velocity (m/s)
2: accelerometer bias, forward (m/s²)
```

## Limits

- A label can be in a state only once. Looking for one that is there twice, or not at all, does not compile.
- nalgebra adds dimensions at the type level up to 127, so a state of blocks can't have more.
- Code that is generic over the blocks has to repeat bounds on `DefaultAllocator`, as for
  [every generic manifold](manifolds.md#the-trait). Code for one state, as above, has none.
