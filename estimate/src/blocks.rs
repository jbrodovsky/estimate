//! States made of blocks: put a filter's state together from parts, each a manifold of its own.
//!
//! A filter for navigation estimates position, velocity and attitude, and then whatever its sensors need:
//! biases, scale errors, a clock, the wind. Written by hand, every such combination is a type of its own, with
//! its own [`Manifold`] and Jacobians. Here a state is a product
//!
//! ```math
//! \mathcal{M} = \mathcal{M}_1 \times \mathcal{M}_2 \times \dots, \qquad
//! (x_1, x_2) \boxplus \begin{bmatrix} \delta_1 \\ \delta_2 \end{bmatrix}
//!   = (x_1 \boxplus \delta_1,\; x_2 \boxplus \delta_2)
//! ```
//!
//! and the program chooses the factors. Sizes are fixed at compile time, and nothing allocates.
//!
//! - [`Block`]: a value with the name of a [`Label`]
//! - [`Joined`]: two parts as one state. A part can be a pair again, so there is no limit on the number of
//!   blocks. [`NoBlocks`] is a part without states.
//! - [`Contains`]: where a block is, for models that use it
//! - [`Layout`]: the blocks of a state at run time, in the order of its error vector
//! - [`BlockProcess`]: how a block moves by itself: [`Constant`], [`RandomWalk`], [`GaussMarkov`] or a type of
//!   yours
//! - [`BaseProcess`] and [`ComposedProcess`]: a base, such as the motion, that depends on all blocks, with
//!   blocks beside it that depend only on themselves
//!
//! # Limits
//!
//! The dimensions are added by nalgebra at the type level, which it can do up to 127.
//!
//! # Examples
//!
//! A cart whose accelerometer has a bias. The motion depends on the bias, and the bias wanders by itself:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::blocks::{BaseProcess, Block, Component, ComposedProcess, Joined, Label, RandomWalk};
//! use estimate::covariance::Dense;
//! use estimate::filter::{Filter, Predict, Update};
//! use estimate::gaussian::Ekf;
//! use estimate::model::LinearMeasurement;
//! use estimate::nalgebra::{Matrix2, Matrix3, Vector1, Vector2};
//!
//! struct Motion;
//! impl Label for Motion {
//!     const NAME: &'static str = "motion";
//!     const COMPONENTS: &'static [Component] = &[Component::new("position", "m"), Component::new("velocity", "m/s")];
//! }
//! struct AccelerometerBias;
//! impl Label for AccelerometerBias {
//!     const NAME: &'static str = "accelerometer bias";
//!     const COMPONENTS: &'static [Component] = &[Component::new("forward", "m/s²")];
//! }
//!
//! type Cart = Block<Motion, Vector2<f64>>;
//! type State = Joined<Cart, Block<AccelerometerBias, Vector1<f64>>>;
//!
//! /// Moves the cart with the measured acceleration, less its bias.
//! struct Accelerate;
//! impl BaseProcess<State> for Accelerate {
//!     type Base = Cart;
//!     /// The measured acceleration in m/s² and the time step in s.
//!     type Input = (f64, f64);
//!     fn time_step(&self, input: &(f64, f64)) -> f64 {
//!         input.1
//!     }
//!     fn transition(&self, state: &State, &(measured, time_step): &(f64, f64)) -> Cart {
//!         let (motion, bias) = (state.block::<Motion, _>(), state.block::<AccelerometerBias, _>());
//!         let acceleration = measured - bias.x;
//!         Block::new(Vector2::new(motion.x + motion.y * time_step, motion.y + acceleration * time_step))
//!     }
//!     fn process_noise(&self, _state: &State, &(_, time_step): &(f64, f64)) -> Matrix2<f64> {
//!         Matrix2::new(0.0, 0.0, 0.0, 1e-4 * time_step)
//!     }
//! }
//!
//! let model = ComposedProcess::new(Accelerate, Block::new(RandomWalk::new(Vector1::new(1e-6))?));
//! let start: State = Joined::new(Block::new(Vector2::zeros()), Block::new(Vector1::zeros()));
//! let mut filter = Ekf::new(start, Dense::new(Matrix3::identity())?)?;
//!
//! // The cart stands still, and its accelerometer reads 0.2 m/s².
//! let position = LinearPosition;
//! # use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
//! # use estimate::nalgebra::Matrix1;
//! # struct LinearPosition;
//! # impl MeasurementModel<State> for LinearPosition { type Z = Vector1<f64>; }
//! # impl GaussianMeasurement<State> for LinearPosition {
//! #     fn observe(&self, state: &State) -> Vector1<f64> { Vector1::new(state.block::<Motion, _>().x) }
//! #     fn measurement_noise(&self, _state: &State) -> Matrix1<f64> { Matrix1::new(0.01) }
//! # }
//! # impl LinearizeMeasurement<State> for LinearPosition {}
//! for _ in 0..200 {
//!     filter.predict(&model, &(0.2, 0.1))?;
//!     filter.update(&position, &Vector1::new(0.0))?;
//! }
//! let bias = filter.belief().mean().block::<AccelerometerBias, _>().x;
//! assert!((bias - 0.2).abs() < 0.01);
//! # Ok::<(), FilterError>(())
//! ```

use core::fmt;
use core::marker::PhantomData;

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, DimName, DimNameAdd, DimNameSum, OMatrix, OVector, RealField, U0};

use crate::FilterError;
use crate::manifold::{Manifold, Tangent};
use crate::model::{
    GaussianProcess, LinearizeProcess, MeasurementMatrix, ProcessModel, StateMatrix, central_difference,
};

/// One number of a block's error vector: what it is, and in which unit.
///
/// # Examples
///
/// ```
/// use estimate::blocks::Component;
///
/// const DOWN: Component = Component::new("down", "m");
/// assert_eq!((DOWN.name, DOWN.unit), ("down", "m"));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Component {
    /// What the number is, such as `down` or `about the vertical`.
    pub name: &'static str,
    /// Its unit, such as `m/s`. Empty for a pure number.
    pub unit: &'static str,
}

impl Component {
    /// A component with a name and a unit.
    ///
    /// # Arguments
    ///
    /// * `name` - What the number is.
    /// * `unit` - Its unit, or an empty string for a pure number.
    ///
    /// # Returns
    ///
    /// The component.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::Component;
    ///
    /// assert_eq!(Component::new("scale error", "").unit, "");
    /// ```
    pub const fn new(name: &'static str, unit: &'static str) -> Self {
        Self { name, unit }
    }
}

/// The name of a block, as a type.
///
/// The type is never made, so an empty `struct` serves. It tells two blocks of the same kind apart, such as the
/// biases of an accelerometer and of a gyroscope, and finds a block in a state: see [`Joined::block`].
///
/// # Examples
///
/// ```
/// use estimate::blocks::{Component, Label};
///
/// struct Wind;
/// impl Label for Wind {
///     const NAME: &'static str = "wind";
///     const COMPONENTS: &'static [Component] = &[Component::new("north", "m/s"), Component::new("east", "m/s")];
/// }
/// assert_eq!(Wind::COMPONENTS[1].name, "east");
/// ```
pub trait Label {
    /// The block's name, for reports.
    const NAME: &'static str;

    /// The components of the block's error vector, in order.
    ///
    /// There must be one for each dimension of the block's value: a [`Block`] with another number does not
    /// compile.
    const COMPONENTS: &'static [Component];
}

/// A value with a name: a block of a state, or the [`BlockProcess`] of the block with that name.
///
/// As a state it is the manifold `X`. A process in a `Block` fits only the state with the same label, so that
/// the noises of two sensors can't be swapped by accident.
///
/// # Examples
///
/// ```
/// use estimate::blocks::{Block, Component, Label};
/// use estimate::manifold::Manifold;
/// use estimate::nalgebra::Vector1;
///
/// struct ClockBias;
/// impl Label for ClockBias {
///     const NAME: &'static str = "clock bias";
///     const COMPONENTS: &'static [Component] = &[Component::new("bias", "m")];
/// }
///
/// let clock = Block::<ClockBias, _>::new(Vector1::new(3.0));
/// assert_eq!(clock.boxplus(&Vector1::new(0.5)).value().x, 3.5);
/// ```
///
/// A label that names another number of components than the value has is refused by the compiler:
///
/// ```compile_fail,E0080
/// use estimate::blocks::{Block, Component, Label};
/// use estimate::manifold::Manifold;
/// use estimate::nalgebra::Vector2;
///
/// struct ClockBias;
/// impl Label for ClockBias {
///     const NAME: &'static str = "clock bias";
///     const COMPONENTS: &'static [Component] = &[Component::new("bias", "m")];
/// }
/// let clock = Block::<ClockBias, _>::new(Vector2::new(3.0, 0.0));
/// let _ = clock.boxminus(&clock);
/// ```
pub struct Block<L, X> {
    value: X,
    label: PhantomData<fn() -> L>,
}

impl<L, X> Block<L, X> {
    /// Gives a value the name `L`.
    ///
    /// # Arguments
    ///
    /// * `value` - The value of the block, or its process model.
    ///
    /// # Returns
    ///
    /// The block.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::blocks::Block;
    /// # struct Wind;
    /// assert_eq!(*Block::<Wind, _>::new(2.0).value(), 2.0);
    /// ```
    pub const fn new(value: X) -> Self {
        Self {
            value,
            label: PhantomData,
        }
    }

    /// The value.
    ///
    /// # Returns
    ///
    /// The value without its name.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::blocks::Block;
    /// # struct Wind;
    /// assert_eq!(*Block::<Wind, _>::new(2.0).value(), 2.0);
    /// ```
    pub const fn value(&self) -> &X {
        &self.value
    }

    /// The value, to change it.
    ///
    /// # Returns
    ///
    /// The value without its name.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::blocks::Block;
    /// # struct Wind;
    /// let mut wind = Block::<Wind, _>::new(2.0);
    /// *wind.value_mut() = 3.0;
    /// assert_eq!(*wind.value(), 3.0);
    /// ```
    pub const fn value_mut(&mut self) -> &mut X {
        &mut self.value
    }
}

// Written out, because `derive` would ask the label for the same traits.
impl<L, X: Clone> Clone for Block<L, X> {
    fn clone(&self) -> Self {
        Self::new(self.value.clone())
    }
}

impl<L, X: Copy> Copy for Block<L, X> {}

impl<L, X: PartialEq> PartialEq for Block<L, X> {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<L, X: Eq> Eq for Block<L, X> {}

impl<L, X: fmt::Debug> fmt::Debug for Block<L, X> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_tuple("Block").field(&self.value).finish()
    }
}

impl<L: Label, X: Manifold> Block<L, X>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    /// Fails the build if the label doesn't name every component.
    const COMPONENTS_AGREE: () = assert!(
        L::COMPONENTS.len() == <X::Dim as DimName>::DIM,
        "the label of a block needs one component for each dimension of the block's value"
    );
}

impl<L: Label, X: Manifold> Manifold for Block<L, X>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    type Scalar = X::Scalar;
    type Dim = X::Dim;

    fn boxplus(&self, delta: &Tangent<Self>) -> Self {
        let () = Self::COMPONENTS_AGREE;
        Self::new(self.value.boxplus(delta))
    }

    fn boxminus(&self, base: &Self) -> Tangent<Self> {
        let () = Self::COMPONENTS_AGREE;
        self.value.boxminus(&base.value)
    }

    fn reset_jacobian(&self, correction: &Tangent<Self>) -> Option<StateMatrix<Self>>
    where
        DefaultAllocator: Allocator<Self::Dim, Self::Dim>,
    {
        self.value.reset_jacobian(correction)
    }
}

/// Two parts as one: the product of two states, or the processes of both.
///
/// ```math
/// (x_1, x_2) \boxplus \begin{bmatrix} \delta_1 \\ \delta_2 \end{bmatrix}
///   = (x_1 \boxplus \delta_1,\; x_2 \boxplus \delta_2), \qquad
/// (y_1, y_2) \boxminus (x_1, x_2) = \begin{bmatrix} y_1 \boxminus x_1 \\ y_2 \boxminus x_2 \end{bmatrix}
/// ```
///
/// The error vector is that of the first part, followed by that of the second. A part is a [`Block`], a
/// [`NoBlocks`] or a pair again. A block that is joined on as the second part leaves the places of all others as they were.
///
/// # Examples
///
/// ```
/// use estimate::blocks::{Block, Component, Joined, Label};
/// use estimate::manifold::Manifold;
/// use estimate::manifold::so2::So2;
/// use estimate::nalgebra::{Vector1, Vector2, Vector3};
///
/// struct Heading;
/// impl Label for Heading {
///     const NAME: &'static str = "heading";
///     const COMPONENTS: &'static [Component] = &[Component::new("about the vertical", "rad")];
/// }
/// struct Wind;
/// impl Label for Wind {
///     const NAME: &'static str = "wind";
///     const COMPONENTS: &'static [Component] = &[Component::new("north", "m/s"), Component::new("east", "m/s")];
/// }
///
/// let state = Joined::new(
///     Block::<Heading, _>::new(So2::from_radians(3.0)),
///     Block::<Wind, _>::new(Vector2::new(5.0, -1.0)),
/// );
/// let moved = state.boxplus(&Vector3::new(0.1, 1.0, 1.0));
/// assert_eq!(moved.block::<Wind, _>(), &Vector2::new(6.0, 0.0));
/// assert!((moved.block::<Heading, _>().radians() - 3.1_f64).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Joined<A, B> {
    /// The part whose errors come first.
    pub first: A,
    /// The part whose errors follow.
    pub second: B,
}

impl<A, B> Joined<A, B> {
    /// Joins two parts.
    ///
    /// # Arguments
    ///
    /// * `first` - The part whose errors come first.
    /// * `second` - The part whose errors follow.
    ///
    /// # Returns
    ///
    /// Both as one.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::Joined;
    ///
    /// assert_eq!(Joined::new(1, 2).second, 2);
    /// ```
    pub const fn new(first: A, second: B) -> Self {
        Self { first, second }
    }

    /// The value of the block with the label `L`.
    ///
    /// `P` is where the block is. The compiler finds it, so write `_`. It is an error if there is no such block,
    /// or if there are two.
    ///
    /// # Returns
    ///
    /// The value.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::blocks::{Block, Component, Joined, Label};
    /// # use estimate::nalgebra::Vector1;
    /// # struct Drift;
    /// # impl Label for Drift {
    /// #     const NAME: &'static str = "drift";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("drift", "m/s")];
    /// # }
    /// # struct Bias;
    /// # impl Label for Bias {
    /// #     const NAME: &'static str = "bias";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("bias", "m")];
    /// # }
    /// let clock = Joined::new(Block::<Bias, _>::new(Vector1::new(3.0)), Block::<Drift, _>::new(Vector1::new(0.1)));
    /// assert_eq!(clock.block::<Drift, _>().x, 0.1);
    /// ```
    pub fn block<L, P>(&self) -> &<Self as Contains<L, P>>::Value
    where
        Self: Contains<L, P>,
        DefaultAllocator:
            Allocator<<Self as Manifold>::Dim> + Allocator<<<Self as Contains<L, P>>::Value as Manifold>::Dim>,
    {
        self.get()
    }

    /// The value of the block with the label `L`, to change it.
    ///
    /// # Returns
    ///
    /// The value.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::blocks::{Block, Component, Joined, Label};
    /// # use estimate::nalgebra::Vector1;
    /// # struct Drift;
    /// # impl Label for Drift {
    /// #     const NAME: &'static str = "drift";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("drift", "m/s")];
    /// # }
    /// # struct Bias;
    /// # impl Label for Bias {
    /// #     const NAME: &'static str = "bias";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("bias", "m")];
    /// # }
    /// let mut clock = Joined::new(Block::<Bias, _>::new(Vector1::new(3.0)), Block::<Drift, _>::new(Vector1::new(0.1)));
    /// clock.block_mut::<Bias, _>().x = 4.0;
    /// assert_eq!(clock.block::<Bias, _>().x, 4.0);
    /// ```
    pub fn block_mut<L, P>(&mut self) -> &mut <Self as Contains<L, P>>::Value
    where
        Self: Contains<L, P>,
        DefaultAllocator:
            Allocator<<Self as Manifold>::Dim> + Allocator<<<Self as Contains<L, P>>::Value as Manifold>::Dim>,
    {
        self.get_mut()
    }
}

/// The error vector of a pair, cut in two.
fn split<T, N, N1, N2>(delta: &OVector<T, N>) -> (OVector<T, N1>, OVector<T, N2>)
where
    T: RealField,
    N: DimName,
    N1: DimName,
    N2: DimName,
    DefaultAllocator: Allocator<N> + Allocator<N1> + Allocator<N2>,
{
    let (mut first, mut second) = (OVector::<T, N1>::zeros(), OVector::<T, N2>::zeros());
    let parts = first.iter_mut().chain(second.iter_mut());
    for (part, whole) in parts.zip(delta.iter()) {
        *part = whole.clone();
    }
    (first, second)
}

/// Copies `part` into `whole`, with its corner at this row and column.
fn place<T, R, C, R1, C1>(whole: &mut OMatrix<T, R, C>, part: &OMatrix<T, R1, C1>, row: usize, column: usize)
where
    T: RealField,
    R: DimName,
    C: DimName,
    R1: DimName,
    C1: DimName,
    DefaultAllocator: Allocator<R, C> + Allocator<R1, C1>,
{
    // Column by column, as slices. A chunk may not be empty, which nalgebra's dimensions can be.
    let columns = whole.as_mut_slice().chunks_exact_mut(R::DIM.max(1)).skip(column);
    for (to, from) in columns.zip(part.as_slice().chunks_exact(R1::DIM.max(1))) {
        if let Some(to) = to.get_mut(row..row.saturating_add(from.len())) {
            to.clone_from_slice(from);
        }
    }
}

/// $\begin{bmatrix} A & 0 \\ 0 & B \end{bmatrix}$.
fn block_diagonal<T, N, N1, N2>(first: &OMatrix<T, N1, N1>, second: &OMatrix<T, N2, N2>) -> OMatrix<T, N, N>
where
    T: RealField,
    N: DimName,
    N1: DimName,
    N2: DimName,
    DefaultAllocator: Allocator<N, N> + Allocator<N1, N1> + Allocator<N2, N2>,
{
    let mut whole = OMatrix::<T, N, N>::zeros();
    place(&mut whole, first, 0, 0);
    place(&mut whole, second, N1::DIM, N1::DIM);
    whole
}

/// The reset Jacobian of one part: exact, or by central differences, or `None` if those are not finite.
fn reset_of_part<X: Manifold>(part: &X, correction: &Tangent<X>) -> Option<StateMatrix<X>>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    part.reset_jacobian(correction)
        .or_else(|| central_difference(correction, |delta: &Tangent<X>| part.boxplus(delta)).ok())
}

impl<T, A, B> Manifold for Joined<A, B>
where
    T: RealField,
    A: Manifold<Scalar = T, Dim: DimNameAdd<B::Dim>>,
    B: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<A::Dim>
        + Allocator<B::Dim>
        + Allocator<A::Dim, A::Dim>
        + Allocator<B::Dim, B::Dim>
        + Allocator<DimNameSum<A::Dim, B::Dim>>,
{
    type Scalar = T;
    type Dim = DimNameSum<A::Dim, B::Dim>;

    fn boxplus(&self, delta: &Tangent<Self>) -> Self {
        let (first, second) = split(delta);
        Self::new(self.first.boxplus(&first), self.second.boxplus(&second))
    }

    fn boxminus(&self, base: &Self) -> Tangent<Self> {
        let mut error = Tangent::<Self>::zeros();
        place(&mut error, &self.first.boxminus(&base.first), 0, 0);
        place(
            &mut error,
            &self.second.boxminus(&base.second),
            <A::Dim as DimName>::DIM,
            0,
        );
        error
    }

    /// Each part's own. A part that doesn't know its Jacobian gets central differences, and the others keep
    /// their exact ones.
    fn reset_jacobian(&self, correction: &Tangent<Self>) -> Option<StateMatrix<Self>>
    where
        DefaultAllocator: Allocator<Self::Dim, Self::Dim>,
    {
        let (first, second) = split(correction);
        let first = reset_of_part(&self.first, &first)?;
        let second = reset_of_part(&self.second, &second)?;
        Some(block_diagonal(&first, &second))
    }
}

/// A part without states.
///
/// It lets the same code run with and without additional blocks: `Joined<Motion, NoBlocks<f64>>` is as large as
/// `Motion`. As a process it is the one that goes with such a part.
///
/// # Examples
///
/// ```
/// use estimate::blocks::NoBlocks;
/// use estimate::manifold::Manifold;
///
/// let nothing = NoBlocks::<f64>::new();
/// assert_eq!(nothing.boxminus(&nothing).len(), 0);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoBlocks<T>(PhantomData<T>);

impl<T> NoBlocks<T> {
    /// The part without states.
    ///
    /// # Returns
    ///
    /// Its only value.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::NoBlocks;
    ///
    /// assert_eq!(NoBlocks::<f32>::new(), NoBlocks::default());
    /// ```
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<T: RealField> Manifold for NoBlocks<T> {
    type Scalar = T;
    type Dim = U0;

    fn boxplus(&self, _delta: &Tangent<Self>) -> Self {
        Self::new()
    }

    fn boxminus(&self, _base: &Self) -> Tangent<Self> {
        Tangent::<Self>::zeros()
    }

    fn reset_jacobian(&self, _correction: &Tangent<Self>) -> Option<StateMatrix<Self>> {
        Some(StateMatrix::<Self>::zeros())
    }
}

/// Where [`Contains`] finds a label: in this very block.
///
/// Never written out: the compiler works it out for `_`.
///
/// # Examples
///
/// ```
/// # use estimate::blocks::{Block, Component, Contains, Here, Label};
/// # use estimate::nalgebra::Vector1;
/// # struct Bias;
/// # impl Label for Bias {
/// #     const NAME: &'static str = "bias";
/// #     const COMPONENTS: &'static [Component] = &[Component::new("bias", "m")];
/// # }
/// assert_eq!(<Block<Bias, Vector1<f64>> as Contains<Bias, Here>>::START, 0);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Here;

/// Where [`Contains`] finds a label: at `P` in the first part of a pair.
///
/// # Examples
///
/// ```
/// # use estimate::blocks::{Block, Component, Contains, Here, InFirst, Joined, Label, NoBlocks};
/// # use estimate::nalgebra::Vector1;
/// # struct Bias;
/// # impl Label for Bias {
/// #     const NAME: &'static str = "bias";
/// #     const COMPONENTS: &'static [Component] = &[Component::new("bias", "m")];
/// # }
/// type State = Joined<Block<Bias, Vector1<f64>>, NoBlocks<f64>>;
/// assert_eq!(<State as Contains<Bias, InFirst<Here>>>::START, 0);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct InFirst<P>(PhantomData<P>);

/// Where [`Contains`] finds a label: at `P` in the second part of a pair.
///
/// # Examples
///
/// ```
/// # use estimate::blocks::{Block, Component, Contains, Here, InSecond, Joined, Label, NoBlocks};
/// # use estimate::nalgebra::Vector1;
/// # struct Bias;
/// # impl Label for Bias {
/// #     const NAME: &'static str = "bias";
/// #     const COMPONENTS: &'static [Component] = &[Component::new("bias", "m")];
/// # }
/// type State = Joined<NoBlocks<f64>, Block<Bias, Vector1<f64>>>;
/// assert_eq!(<State as Contains<Bias, InSecond<Here>>>::START, 0);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct InSecond<P>(PhantomData<P>);

/// A state that has a block with the label `L`, at the place `P`.
///
/// A model that needs a block asks for this and works with every state that has it. [`Block`] and [`Joined`]
/// implement it. Rust wants a type parameter such as `P` to appear in the model's type, so a model for any
/// state carries it along, as here:
///
/// # Examples
///
/// ```
/// use core::marker::PhantomData;
/// use estimate::FilterError;
/// use estimate::blocks::{Block, Component, Contains, Joined, Label};
/// use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel, MeasurementMatrix};
/// use estimate::nalgebra::allocator::Allocator;
/// use estimate::nalgebra::{DefaultAllocator, Matrix1, OMatrix, U1, Vector1, Vector2};
///
/// struct Height;
/// impl Label for Height {
///     const NAME: &'static str = "height";
///     const COMPONENTS: &'static [Component] = &[Component::new("up", "m")];
/// }
/// struct BarometerBias;
/// impl Label for BarometerBias {
///     const NAME: &'static str = "barometer bias";
///     const COMPONENTS: &'static [Component] = &[Component::new("up", "m")];
/// }
///
/// /// A height with a bias, in any state that has both.
/// struct Barometer<P>(PhantomData<P>);
///
/// impl<S, P, Q> MeasurementModel<S> for Barometer<(P, Q)>
/// where
///     S: Contains<Height, P, Value = Vector1<f64>> + Contains<BarometerBias, Q, Value = Vector1<f64>>,
///     DefaultAllocator: Allocator<S::Dim> + Allocator<U1>,
/// {
///     type Z = Vector1<f64>;
/// }
/// impl<S, P, Q> GaussianMeasurement<S> for Barometer<(P, Q)>
/// where
///     S: Contains<Height, P, Value = Vector1<f64>> + Contains<BarometerBias, Q, Value = Vector1<f64>>,
///     S: estimate::manifold::Manifold<Scalar = f64>,
///     DefaultAllocator: Allocator<S::Dim> + Allocator<U1>,
/// {
///     fn observe(&self, state: &S) -> Vector1<f64> {
///         Contains::<Height, P>::get(state) + Contains::<BarometerBias, Q>::get(state)
///     }
///     fn measurement_noise(&self, _state: &S) -> Matrix1<f64> {
///         Matrix1::new(0.04)
///     }
/// }
/// impl<S, P, Q> LinearizeMeasurement<S> for Barometer<(P, Q)>
/// where
///     S: Contains<Height, P, Value = Vector1<f64>> + Contains<BarometerBias, Q, Value = Vector1<f64>>,
///     S: estimate::manifold::Manifold<Scalar = f64>,
///     DefaultAllocator: Allocator<S::Dim> + Allocator<U1> + Allocator<U1, S::Dim>,
/// {
///     fn observation_jacobian(&self, _state: &S) -> Result<MeasurementMatrix<S, Vector1<f64>>, FilterError> {
///         let mut jacobian = OMatrix::<f64, U1, S::Dim>::zeros();
///         <S as Contains<Height, P>>::set_columns(&mut jacobian, &Matrix1::new(1.0));
///         <S as Contains<BarometerBias, Q>>::set_columns(&mut jacobian, &Matrix1::new(1.0));
///         Ok(jacobian)
///     }
/// }
///
/// let state = Joined::new(Block::<BarometerBias, _>::new(Vector1::new(2.0)), Block::<Height, _>::new(Vector1::new(100.0)));
/// // The places are found by the compiler here, too.
/// assert_eq!(Barometer(PhantomData).observe(&state).x, 102.0);
/// ```
pub trait Contains<L, P>: Manifold
where
    DefaultAllocator: Allocator<Self::Dim> + Allocator<<Self::Value as Manifold>::Dim>,
{
    /// The manifold of the block.
    type Value: Manifold<Scalar = Self::Scalar>;

    /// Where the errors of the block start in the error vector of the state.
    const START: usize;

    /// The value of the block.
    ///
    /// # Returns
    ///
    /// The value.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::blocks::{Block, Component, Contains, Label};
    /// # use estimate::nalgebra::Vector1;
    /// # struct Bias;
    /// # impl Label for Bias {
    /// #     const NAME: &'static str = "bias";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("bias", "m")];
    /// # }
    /// let state = Block::<Bias, _>::new(Vector1::new(2.0));
    /// assert_eq!(Contains::<Bias, _>::get(&state).x, 2.0);
    /// ```
    fn get(&self) -> &Self::Value;

    /// The value of the block, to change it.
    ///
    /// # Returns
    ///
    /// The value.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::blocks::{Block, Component, Contains, Label};
    /// # use estimate::nalgebra::Vector1;
    /// # struct Bias;
    /// # impl Label for Bias {
    /// #     const NAME: &'static str = "bias";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("bias", "m")];
    /// # }
    /// let mut state = Block::<Bias, _>::new(Vector1::new(2.0));
    /// Contains::<Bias, _>::get_mut(&mut state).x = 1.0;
    /// assert_eq!(state.value().x, 1.0);
    /// ```
    fn get_mut(&mut self) -> &mut Self::Value;

    /// Writes the derivative with respect to this block into a Jacobian with respect to the state.
    ///
    /// Leave the columns of blocks that a model doesn't use at zero: the filters skip zeros.
    ///
    /// # Arguments
    ///
    /// * `jacobian` - The Jacobian with respect to the whole state.
    /// * `columns` - The one with respect to this block.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::blocks::{Block, Component, Contains, Joined, Label};
    /// # use estimate::nalgebra::{Matrix1, RowVector2, Vector1};
    /// # struct Bias;
    /// # impl Label for Bias {
    /// #     const NAME: &'static str = "bias";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("bias", "m")];
    /// # }
    /// # struct Height;
    /// # impl Label for Height {
    /// #     const NAME: &'static str = "height";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("up", "m")];
    /// # }
    /// type State = Joined<Block<Height, Vector1<f64>>, Block<Bias, Vector1<f64>>>;
    /// let mut jacobian = RowVector2::zeros();
    /// <State as Contains<Bias, _>>::set_columns(&mut jacobian, &Matrix1::new(3.0));
    /// assert_eq!(jacobian, RowVector2::new(0.0, 3.0));
    /// ```
    fn set_columns<M: DimName>(
        jacobian: &mut OMatrix<Self::Scalar, M, Self::Dim>,
        columns: &OMatrix<Self::Scalar, M, <Self::Value as Manifold>::Dim>,
    ) where
        DefaultAllocator: Allocator<M, Self::Dim> + Allocator<M, <Self::Value as Manifold>::Dim>,
    {
        place(jacobian, columns, 0, Self::START);
    }

    /// The rows of the state's error vector that belong to this block.
    ///
    /// # Returns
    ///
    /// `true` for each of them, to mark the block in [`Considered`](crate::covariance::Considered).
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::blocks::{Block, Component, Contains, Joined, Label};
    /// # use estimate::nalgebra::Vector1;
    /// # struct Bias;
    /// # impl Label for Bias {
    /// #     const NAME: &'static str = "bias";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("bias", "m")];
    /// # }
    /// # struct Height;
    /// # impl Label for Height {
    /// #     const NAME: &'static str = "height";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("up", "m")];
    /// # }
    /// type State = Joined<Block<Height, Vector1<f64>>, Block<Bias, Vector1<f64>>>;
    /// assert_eq!(<State as Contains<Bias, _>>::rows().as_slice(), [false, true]);
    /// ```
    fn rows() -> OVector<bool, Self::Dim> {
        let mut rows = OVector::<bool, Self::Dim>::from_element(false);
        let dimension = <<Self::Value as Manifold>::Dim as DimName>::DIM;
        rows.iter_mut()
            .skip(Self::START)
            .take(dimension)
            .for_each(|row| *row = true);
        rows
    }
}

impl<L: Label, X: Manifold> Contains<L, Here> for Block<L, X>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    type Value = X;
    const START: usize = 0;

    fn get(&self) -> &X {
        &self.value
    }

    fn get_mut(&mut self) -> &mut X {
        &mut self.value
    }
}

impl<T, L, P, A, B> Contains<L, InFirst<P>> for Joined<A, B>
where
    T: RealField,
    A: Contains<L, P> + Manifold<Scalar = T, Dim: DimNameAdd<B::Dim>>,
    B: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<A::Dim>
        + Allocator<B::Dim>
        + Allocator<A::Dim, A::Dim>
        + Allocator<B::Dim, B::Dim>
        + Allocator<DimNameSum<A::Dim, B::Dim>>
        + Allocator<<A::Value as Manifold>::Dim>,
{
    type Value = A::Value;
    const START: usize = A::START;

    fn get(&self) -> &A::Value {
        self.first.get()
    }

    fn get_mut(&mut self) -> &mut A::Value {
        self.first.get_mut()
    }
}

impl<T, L, P, A, B> Contains<L, InSecond<P>> for Joined<A, B>
where
    T: RealField,
    A: Manifold<Scalar = T, Dim: DimNameAdd<B::Dim>>,
    B: Contains<L, P> + Manifold<Scalar = T>,
    DefaultAllocator: Allocator<A::Dim>
        + Allocator<B::Dim>
        + Allocator<A::Dim, A::Dim>
        + Allocator<B::Dim, B::Dim>
        + Allocator<DimNameSum<A::Dim, B::Dim>>
        + Allocator<<B::Value as Manifold>::Dim>,
{
    type Value = B::Value;
    const START: usize = <A::Dim as DimName>::DIM.saturating_add(B::START);

    fn get(&self) -> &B::Value {
        self.second.get()
    }

    fn get_mut(&mut self) -> &mut B::Value {
        self.second.get_mut()
    }
}

/// A block as [`Layout`] describes it: its name, and where its errors are.
///
/// # Examples
///
/// ```
/// use estimate::blocks::{Block, Component, Label, Layout};
/// use estimate::nalgebra::Vector1;
///
/// struct ClockBias;
/// impl Label for ClockBias {
///     const NAME: &'static str = "clock bias";
///     const COMPONENTS: &'static [Component] = &[Component::new("bias", "m")];
/// }
/// let place = Block::<ClockBias, Vector1<f64>>::block_at(0);
/// let described = place.map(|place| (place.name, place.start, place.components.len()));
/// assert_eq!(described, Some(("clock bias", 0, 1)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct BlockPlace {
    /// The name of the block.
    pub name: &'static str,
    /// Where its errors start in the error vector of the state.
    pub start: usize,
    /// Its components, in order.
    pub components: &'static [Component],
}

impl BlockPlace {
    /// The place of a block, for a state of your own that implements [`Layout`] by hand.
    ///
    /// # Arguments
    ///
    /// * `name` - The name of the block.
    /// * `start` - Where its errors start in the error vector of the state.
    /// * `components` - Its components, in order. Their number is the size of the block.
    ///
    /// # Returns
    ///
    /// The place.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::{BlockPlace, Component};
    ///
    /// const GYRO_BIAS: BlockPlace = BlockPlace::new(
    ///     "gyroscope bias",
    ///     9,
    ///     &[Component::new("x", "rad/s"), Component::new("y", "rad/s"), Component::new("z", "rad/s")],
    /// );
    /// assert_eq!(GYRO_BIAS.start, 9);
    /// assert_eq!(GYRO_BIAS.components.len(), 3);
    /// ```
    #[must_use]
    pub const fn new(name: &'static str, start: usize, components: &'static [Component]) -> Self {
        Self {
            name,
            start,
            components,
        }
    }

    /// The part of a covariance that belongs to this block alone.
    ///
    /// For an [`ErrorBudget`](crate::budget::ErrorBudget), where the uncertainty of each block at the start can be a
    /// source of its own. If no two blocks are correlated, the parts of all blocks add up to the covariance. A
    /// correlation between two blocks is in no part.
    ///
    /// # Arguments
    ///
    /// * `covariance` - A covariance of the whole state, $n \times n$.
    ///
    /// # Returns
    ///
    /// The same matrix with zeros outside the rows and columns of the block.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::{Block, Component, Joined, Label, Layout};
    /// use estimate::nalgebra::{Matrix2, Vector1};
    ///
    /// struct Height;
    /// impl Label for Height {
    ///     const NAME: &'static str = "height";
    ///     const COMPONENTS: &'static [Component] = &[Component::new("up", "m")];
    /// }
    /// struct Offset;
    /// impl Label for Offset {
    ///     const NAME: &'static str = "barometer offset";
    ///     const COMPONENTS: &'static [Component] = &[Component::new("up", "m")];
    /// }
    /// type State = Joined<Block<Height, Vector1<f64>>, Block<Offset, Vector1<f64>>>;
    ///
    /// let covariance = Matrix2::new(4.0, 0.5, 0.5, 9.0);
    /// let mut parts = State::blocks().map(|block| (block.name, block.part_of(&covariance)));
    /// assert_eq!(parts.next(), Some(("height", Matrix2::new(4.0, 0.0, 0.0, 0.0))));
    /// assert_eq!(parts.next(), Some(("barometer offset", Matrix2::new(0.0, 0.0, 0.0, 9.0))));
    /// ```
    pub fn part_of<T: RealField, N: DimName>(&self, covariance: &OMatrix<T, N, N>) -> OMatrix<T, N, N>
    where
        DefaultAllocator: Allocator<N, N>,
    {
        let rows = self.start..self.start.saturating_add(self.components.len());
        covariance.map_with_location(|row, column, entry| {
            if rows.contains(&row) && rows.contains(&column) {
                entry
            } else {
                T::zero()
            }
        })
    }
}

/// A state that can say which blocks it has, in the order of its error vector.
///
/// For reports and checks at run time. A model uses [`Contains`], which the compiler checks.
///
/// # Examples
///
/// ```
/// use estimate::blocks::{Block, Component, Joined, Label, Layout};
/// use estimate::nalgebra::{Vector1, Vector2};
///
/// struct Wind;
/// impl Label for Wind {
///     const NAME: &'static str = "wind";
///     const COMPONENTS: &'static [Component] = &[Component::new("north", "m/s"), Component::new("east", "m/s")];
/// }
/// struct ClockBias;
/// impl Label for ClockBias {
///     const NAME: &'static str = "clock bias";
///     const COMPONENTS: &'static [Component] = &[Component::new("bias", "m")];
/// }
/// type State = Joined<Block<Wind, Vector2<f64>>, Block<ClockBias, Vector1<f64>>>;
///
/// let starts: Vec<_> = State::blocks().map(|block| (block.name, block.start)).collect();
/// assert_eq!(starts, [("wind", 0), ("clock bias", 2)]);
/// ```
pub trait Layout: Manifold
where
    DefaultAllocator: Allocator<Self::Dim>,
{
    /// How many blocks there are.
    const BLOCKS: usize;

    /// One of the blocks.
    ///
    /// # Arguments
    ///
    /// * `index` - Which block, from 0, in the order of the error vector.
    ///
    /// # Returns
    ///
    /// The block, or `None` if there are not so many.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::{Layout, NoBlocks};
    ///
    /// assert_eq!(NoBlocks::<f64>::block_at(0), None);
    /// ```
    fn block_at(index: usize) -> Option<BlockPlace>;

    /// All blocks, in the order of the error vector.
    ///
    /// # Returns
    ///
    /// An iterator over them.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::{Layout, NoBlocks};
    ///
    /// assert_eq!(NoBlocks::<f64>::blocks().count(), 0);
    /// ```
    fn blocks() -> impl Iterator<Item = BlockPlace> {
        (0..Self::BLOCKS).filter_map(Self::block_at)
    }

    /// What one row of the error vector is.
    ///
    /// # Arguments
    ///
    /// * `row` - The row, from 0.
    ///
    /// # Returns
    ///
    /// The block it belongs to and its component, or `None` past the end.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::{Block, Component, Label, Layout};
    /// use estimate::nalgebra::Vector2;
    ///
    /// struct Wind;
    /// impl Label for Wind {
    ///     const NAME: &'static str = "wind";
    ///     const COMPONENTS: &'static [Component] = &[Component::new("north", "m/s"), Component::new("east", "m/s")];
    /// }
    /// let second = Block::<Wind, Vector2<f64>>::component_at(1);
    /// let described = second.map(|(block, component)| (block.name, component.name, component.unit));
    /// assert_eq!(described, Some(("wind", "east", "m/s")));
    /// ```
    fn component_at(row: usize) -> Option<(BlockPlace, Component)> {
        Self::blocks().find_map(|block| {
            let component = block.components.get(row.checked_sub(block.start)?)?;
            Some((block, *component))
        })
    }
}

impl<L: Label, X: Manifold> Layout for Block<L, X>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    const BLOCKS: usize = 1;

    fn block_at(index: usize) -> Option<BlockPlace> {
        let () = Self::COMPONENTS_AGREE;
        (index == 0).then_some(BlockPlace {
            name: L::NAME,
            start: 0,
            components: L::COMPONENTS,
        })
    }
}

impl<T: RealField> Layout for NoBlocks<T> {
    const BLOCKS: usize = 0;

    fn block_at(_index: usize) -> Option<BlockPlace> {
        None
    }
}

impl<T, A, B> Layout for Joined<A, B>
where
    T: RealField,
    A: Layout + Manifold<Scalar = T, Dim: DimNameAdd<B::Dim>>,
    B: Layout + Manifold<Scalar = T>,
    DefaultAllocator: Allocator<A::Dim>
        + Allocator<B::Dim>
        + Allocator<A::Dim, A::Dim>
        + Allocator<B::Dim, B::Dim>
        + Allocator<DimNameSum<A::Dim, B::Dim>>,
{
    const BLOCKS: usize = A::BLOCKS.saturating_add(B::BLOCKS);

    fn block_at(index: usize) -> Option<BlockPlace> {
        let Some(index) = index.checked_sub(A::BLOCKS) else {
            return A::block_at(index);
        };
        let place = B::block_at(index)?;
        Some(BlockPlace {
            start: place.start.saturating_add(<A::Dim as DimName>::DIM),
            ..place
        })
    }
}

/// How a block moves by itself over a time step, whatever the rest of the state does.
///
/// ```math
/// x_{k+1} = f(x_k, \Delta t) \boxplus w_k, \qquad w_k \sim \mathcal{N}\big(0, Q(\Delta t)\big)
/// ```
///
/// [`Constant`], [`RandomWalk`] and [`GaussMarkov`] are the usual ones. A `Block<L, P>` holds the process `P` of
/// the block with the label `L`, and a [`Joined`] of them moves a [`Joined`] of blocks.
///
/// The time steps of the built-in ones can be split: two half steps do what the whole step does.
///
/// # Examples
///
/// A clock whose bias grows with its drift:
///
/// ```
/// use estimate::FilterError;
/// use estimate::blocks::BlockProcess;
/// use estimate::nalgebra::{Matrix2, Vector2};
///
/// struct Clock;
/// impl BlockProcess<Vector2<f64>> for Clock {
///     fn transition(&self, clock: &Vector2<f64>, time_step: &f64) -> Vector2<f64> {
///         Vector2::new(clock.x + clock.y * time_step, clock.y)
///     }
///     fn process_noise(&self, _clock: &Vector2<f64>, time_step: &f64) -> Matrix2<f64> {
///         Matrix2::from_diagonal(&Vector2::new(0.01 * time_step, 1e-4 * time_step))
///     }
/// }
///
/// // The Jacobian comes from central differences unless it is written out.
/// let jacobian = Clock.transition_jacobian(&Vector2::new(1.0, 0.1), &0.5)?;
/// assert!((jacobian - Matrix2::new(1.0, 0.5, 0.0, 1.0)).norm() < 1e-9);
/// # Ok::<(), FilterError>(())
/// ```
pub trait BlockProcess<X: Manifold>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// Where the block goes without noise, $f(x, \Delta t)$.
    ///
    /// # Arguments
    ///
    /// * `block` - The value $x$ of the block.
    /// * `time_step` - The time step $\Delta t$ in seconds.
    ///
    /// # Returns
    ///
    /// The value after the step.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::{BlockProcess, Constant};
    /// use estimate::nalgebra::Vector1;
    ///
    /// assert_eq!(Constant.transition(&Vector1::new(2.0), &0.1).x, 2.0);
    /// ```
    fn transition(&self, block: &X, time_step: &X::Scalar) -> X;

    /// The covariance $Q$ of the noise of the step, in the tangent space at the new value.
    ///
    /// # Arguments
    ///
    /// * `block` - The value $x$ of the block before the step.
    /// * `time_step` - The time step $\Delta t$ in seconds.
    ///
    /// # Returns
    ///
    /// The covariance.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::{BlockProcess, Constant};
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// assert_eq!(Constant.process_noise(&Vector1::new(2.0), &0.1), Matrix1::new(0.0));
    /// ```
    fn process_noise(&self, block: &X, time_step: &X::Scalar) -> StateMatrix<X>;

    /// The Jacobian $F = \partial [f(x \boxplus \delta) \boxminus f(x)] / \partial \delta$.
    ///
    /// By central differences unless overridden, as in [`LinearizeProcess`].
    ///
    /// # Arguments
    ///
    /// * `block` - The value $x$ of the block before the step.
    /// * `time_step` - The time step $\Delta t$ in seconds.
    ///
    /// # Returns
    ///
    /// The Jacobian.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if the model gives a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::blocks::{BlockProcess, Constant};
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// assert_eq!(Constant.transition_jacobian(&Vector1::new(2.0), &0.1)?, Matrix1::new(1.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn transition_jacobian(&self, block: &X, time_step: &X::Scalar) -> Result<StateMatrix<X>, FilterError> {
        central_difference(block, |block: &X| self.transition(block, time_step))
    }
}

impl<L: Label, X: Manifold, P: BlockProcess<X>> BlockProcess<Block<L, X>> for Block<L, P>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    fn transition(&self, block: &Block<L, X>, time_step: &X::Scalar) -> Block<L, X> {
        Block::new(self.value.transition(&block.value, time_step))
    }

    fn process_noise(&self, block: &Block<L, X>, time_step: &X::Scalar) -> StateMatrix<X> {
        self.value.process_noise(&block.value, time_step)
    }

    fn transition_jacobian(&self, block: &Block<L, X>, time_step: &X::Scalar) -> Result<StateMatrix<X>, FilterError> {
        self.value.transition_jacobian(&block.value, time_step)
    }
}

impl<T: RealField> BlockProcess<Self> for NoBlocks<T> {
    fn transition(&self, _block: &Self, _time_step: &T) -> Self {
        Self::new()
    }

    fn process_noise(&self, _block: &Self, _time_step: &T) -> StateMatrix<Self> {
        StateMatrix::<Self>::zeros()
    }

    fn transition_jacobian(&self, _block: &Self, _time_step: &T) -> Result<StateMatrix<Self>, FilterError> {
        Ok(StateMatrix::<Self>::zeros())
    }
}

impl<T, A, B, P, Q> BlockProcess<Joined<A, B>> for Joined<P, Q>
where
    T: RealField,
    A: Manifold<Scalar = T, Dim: DimNameAdd<B::Dim>>,
    B: Manifold<Scalar = T>,
    P: BlockProcess<A>,
    Q: BlockProcess<B>,
    DefaultAllocator: Allocator<A::Dim>
        + Allocator<B::Dim>
        + Allocator<A::Dim, A::Dim>
        + Allocator<B::Dim, B::Dim>
        + Allocator<DimNameSum<A::Dim, B::Dim>>
        + Allocator<DimNameSum<A::Dim, B::Dim>, DimNameSum<A::Dim, B::Dim>>,
{
    fn transition(&self, block: &Joined<A, B>, time_step: &T) -> Joined<A, B> {
        Joined::new(
            self.first.transition(&block.first, time_step),
            self.second.transition(&block.second, time_step),
        )
    }

    fn process_noise(&self, block: &Joined<A, B>, time_step: &T) -> StateMatrix<Joined<A, B>> {
        block_diagonal(
            &self.first.process_noise(&block.first, time_step),
            &self.second.process_noise(&block.second, time_step),
        )
    }

    fn transition_jacobian(
        &self,
        block: &Joined<A, B>,
        time_step: &T,
    ) -> Result<StateMatrix<Joined<A, B>>, FilterError> {
        Ok(block_diagonal(
            &self.first.transition_jacobian(&block.first, time_step)?,
            &self.second.transition_jacobian(&block.second, time_step)?,
        ))
    }
}

/// A block that never changes, such as a lever arm: $x_{k+1} = x_k$.
///
/// The filter becomes surer of it with every measurement, without a limit.
///
/// # Examples
///
/// ```
/// use estimate::blocks::{BlockProcess, Constant};
/// use estimate::nalgebra::Vector2;
///
/// let lever_arm = Vector2::new(0.5, -0.1);
/// assert_eq!(Constant.transition(&lever_arm, &0.01), lever_arm);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Constant;

impl<X: Manifold> BlockProcess<X> for Constant
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    fn transition(&self, block: &X, _time_step: &X::Scalar) -> X {
        block.clone()
    }

    fn process_noise(&self, _block: &X, _time_step: &X::Scalar) -> StateMatrix<X> {
        StateMatrix::<X>::zeros()
    }

    fn transition_jacobian(&self, _block: &X, _time_step: &X::Scalar) -> Result<StateMatrix<X>, FilterError> {
        Ok(StateMatrix::<X>::identity())
    }
}

/// A block that wanders without a limit, on any manifold.
///
/// ```math
/// x_{k+1} = x_k \boxplus w_k, \qquad
/// w_k \sim \mathcal{N}\big(0, \operatorname{diag}(q) \, \Delta t \big)
/// ```
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::blocks::{BlockProcess, RandomWalk};
/// use estimate::nalgebra::Vector1;
///
/// // 0.01 m/s of new error per square root of a second.
/// let bias = RandomWalk::new(Vector1::new(1e-4))?;
/// assert!((bias.process_noise(&Vector1::new(0.3), &4.0).x - 4e-4_f64).abs() < 1e-18);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RandomWalk<V> {
    variance_rate: V,
}

impl<T: RealField, N: DimName> RandomWalk<OVector<T, N>>
where
    DefaultAllocator: Allocator<N>,
{
    /// A walk whose variance grows at this rate.
    ///
    /// # Arguments
    ///
    /// * `variance_rate` - The variance $q$ that each component gains per second, in the square of its unit
    ///   per second.
    ///
    /// # Returns
    ///
    /// The process.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if a rate is negative or not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::blocks::RandomWalk;
    /// use estimate::nalgebra::Vector1;
    ///
    /// assert_eq!(RandomWalk::new(Vector1::new(-1.0)), Err(FilterError::InvalidArgument));
    /// ```
    pub fn new(variance_rate: OVector<T, N>) -> Result<Self, FilterError> {
        check_not_negative(&variance_rate)?;
        Ok(Self { variance_rate })
    }
}

impl<T: RealField, X: Manifold<Scalar = T>> BlockProcess<X> for RandomWalk<Tangent<X>>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    fn transition(&self, block: &X, _time_step: &T) -> X {
        block.clone()
    }

    fn process_noise(&self, _block: &X, time_step: &T) -> StateMatrix<X> {
        OMatrix::from_diagonal(&(&self.variance_rate * time_step.clone()))
    }

    fn transition_jacobian(&self, _block: &X, _time_step: &T) -> Result<StateMatrix<X>, FilterError> {
        Ok(StateMatrix::<X>::identity())
    }
}

/// A block that wanders and is drawn back to zero: a first-order Gauss-Markov process.
///
/// ```math
/// x_{k+1} = e^{-\Delta t / \tau} x_k + w_k, \qquad
/// w_k \sim \mathcal{N}\big(0, \operatorname{diag}(\sigma^2)\, (1 - e^{-2 \Delta t / \tau}) \big)
/// ```
///
/// Left alone, its deviation settles at $\sigma$, and values further apart than the time constant $\tau$ hardly
/// know of each other. This is exact for any time step.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::blocks::{BlockProcess, GaussMarkov};
/// use estimate::nalgebra::Vector1;
///
/// let wind = GaussMarkov::new(Vector1::new(2.0), 60.0)?;
/// // After a minute without news, 1/e of the estimate is left.
/// let later = wind.transition(&Vector1::new(5.0), &60.0);
/// assert!((later.x - 5.0 * (-1.0_f64).exp()).abs() < 1e-12);
/// // After an hour, all that is known is its usual size.
/// assert!((wind.process_noise(&later, &3600.0).x - 4.0).abs() < 1e-12);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GaussMarkov<T, V> {
    variance: V,
    time_constant: T,
}

impl<T: RealField, N: DimName> GaussMarkov<T, OVector<T, N>>
where
    DefaultAllocator: Allocator<N>,
{
    /// A process with this deviation and time constant.
    ///
    /// # Arguments
    ///
    /// * `deviation` - The standard deviation $\sigma$ of each component in the long run, in its unit.
    /// * `time_constant` - The time constant $\tau$ in seconds, the same for all components.
    ///
    /// # Returns
    ///
    /// The process.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if a deviation is negative, if the time constant is not positive, or if
    /// one of them or the square of a deviation is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::blocks::GaussMarkov;
    /// use estimate::nalgebra::Vector1;
    ///
    /// assert_eq!(GaussMarkov::new(Vector1::new(2.0), 0.0), Err(FilterError::InvalidArgument));
    /// ```
    pub fn new(deviation: OVector<T, N>, time_constant: T) -> Result<Self, FilterError> {
        check_not_negative(&deviation)?;
        let mut variance = deviation;
        variance.apply(|deviation| *deviation *= deviation.clone());
        check_not_negative(&variance)?;
        if time_constant.is_finite() && time_constant > T::zero() {
            Ok(Self {
                variance,
                time_constant,
            })
        } else {
            Err(FilterError::InvalidArgument)
        }
    }

    /// $e^{-\Delta t / \tau}$, what is left of a value after the step.
    fn remaining(&self, time_step: &T) -> T {
        (-time_step.clone() / self.time_constant.clone()).exp()
    }
}

impl<T: RealField, N: DimName> BlockProcess<OVector<T, N>> for GaussMarkov<T, OVector<T, N>>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    fn transition(&self, block: &OVector<T, N>, time_step: &T) -> OVector<T, N> {
        block * self.remaining(time_step)
    }

    fn process_noise(&self, _block: &OVector<T, N>, time_step: &T) -> OMatrix<T, N, N> {
        // 1 - exp(-2 Δt / τ), without losing the digits of a short step.
        let exponent = -(time_step.clone() + time_step.clone()) / self.time_constant.clone();
        OMatrix::from_diagonal(&(&self.variance * -exponent.exp_m1()))
    }

    fn transition_jacobian(&self, _block: &OVector<T, N>, time_step: &T) -> Result<OMatrix<T, N, N>, FilterError> {
        Ok(OMatrix::<T, N, N>::from_diagonal_element(self.remaining(time_step)))
    }
}

/// [`FilterError::InvalidArgument`] unless every entry is finite and at least zero.
fn check_not_negative<T: RealField, N: DimName>(values: &OVector<T, N>) -> Result<(), FilterError>
where
    DefaultAllocator: Allocator<N>,
{
    if values.iter().all(|value| value.is_finite() && *value >= T::zero()) {
        Ok(())
    } else {
        Err(FilterError::InvalidArgument)
    }
}

/// How the base of a state moves, given the whole state.
///
/// The base is the part that uses the others: the motion of a vehicle, whose measured rotation has the bias of
/// the gyroscope in it. A [`ComposedProcess`] puts it together with the blocks that move by themselves.
///
/// `S` is the whole state. A base that works with several compositions is generic over it and asks for the blocks
/// that it needs with [`Contains`].
///
/// # Examples
///
/// ```
/// use estimate::blocks::{BaseProcess, Block, BlockProcess, Component, ComposedProcess, Constant, Joined, Label};
/// use estimate::nalgebra::{Matrix1, Matrix2, RowVector2, Vector1};
/// struct Position;
/// impl Label for Position {
///     const NAME: &'static str = "position";
///     const COMPONENTS: &'static [Component] = &[Component::new("forward", "m")];
/// }
/// struct Bias;
/// impl Label for Bias {
///     const NAME: &'static str = "speed bias";
///     const COMPONENTS: &'static [Component] = &[Component::new("forward", "m/s")];
/// }
/// type Place = Block<Position, Vector1<f64>>;
/// type State = Joined<Place, Block<Bias, Vector1<f64>>>;
/// /// Moves by a measured speed, less its bias.
/// struct Move;
/// impl BaseProcess<State> for Move {
///     type Base = Place;
///     /// The measured speed in m/s and the time step in s.
///     type Input = (f64, f64);
///     fn time_step(&self, input: &(f64, f64)) -> f64 {
///         input.1
///     }
///     fn transition(&self, state: &State, &(speed, time_step): &(f64, f64)) -> Place {
///         let start = state.block::<Position, _>();
///         Block::new(start + (Vector1::new(speed) - state.block::<Bias, _>()) * time_step)
///     }
///     fn process_noise(&self, _state: &State, &(_, time_step): &(f64, f64)) -> Matrix1<f64> {
///         Matrix1::new(0.01 * time_step)
///     }
/// }
/// let state: State = Joined::new(Block::new(Vector1::new(1.0)), Block::new(Vector1::new(0.5)));
///
/// assert_eq!(Move.transition(&state, &(2.0, 1.0)).value().x, 2.5);
/// ```
pub trait BaseProcess<S: Manifold>
where
    DefaultAllocator: Allocator<S::Dim>
        + Allocator<<Self::Base as Manifold>::Dim>
        + Allocator<<Self::Base as Manifold>::Dim, <Self::Base as Manifold>::Dim>
        + Allocator<<Self::Base as Manifold>::Dim, S::Dim>,
{
    /// The part of the state that this moves.
    type Base: Manifold<Scalar = S::Scalar>;

    /// What drives the step, such as the measurements of an IMU and their duration.
    type Input;

    /// How long the step is, for the blocks beside the base.
    ///
    /// # Arguments
    ///
    /// * `input` - What drives the step.
    ///
    /// # Returns
    ///
    /// The time step in seconds.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::blocks::{BaseProcess, Block, BlockProcess, Component, ComposedProcess, Constant, Joined, Label};
    /// # use estimate::nalgebra::{Matrix1, Matrix2, RowVector2, Vector1};
    /// # struct Position;
    /// # impl Label for Position {
    /// #     const NAME: &'static str = "position";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("forward", "m")];
    /// # }
    /// # struct Bias;
    /// # impl Label for Bias {
    /// #     const NAME: &'static str = "speed bias";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("forward", "m/s")];
    /// # }
    /// # type Place = Block<Position, Vector1<f64>>;
    /// # type State = Joined<Place, Block<Bias, Vector1<f64>>>;
    /// # /// Moves by a measured speed, less its bias.
    /// # struct Move;
    /// # impl BaseProcess<State> for Move {
    /// #     type Base = Place;
    /// #     /// The measured speed in m/s and the time step in s.
    /// #     type Input = (f64, f64);
    /// #     fn time_step(&self, input: &(f64, f64)) -> f64 {
    /// #         input.1
    /// #     }
    /// #     fn transition(&self, state: &State, &(speed, time_step): &(f64, f64)) -> Place {
    /// #         let start = state.block::<Position, _>();
    /// #         Block::new(start + (Vector1::new(speed) - state.block::<Bias, _>()) * time_step)
    /// #     }
    /// #     fn process_noise(&self, _state: &State, &(_, time_step): &(f64, f64)) -> Matrix1<f64> {
    /// #         Matrix1::new(0.01 * time_step)
    /// #     }
    /// # }
    /// # let state: State = Joined::new(Block::new(Vector1::new(1.0)), Block::new(Vector1::new(0.5)));
    /// assert_eq!(BaseProcess::<State>::time_step(&Move, &(2.0, 0.1)), 0.1);
    /// ```
    fn time_step(&self, input: &Self::Input) -> S::Scalar;

    /// Where the base goes without noise.
    ///
    /// # Arguments
    ///
    /// * `state` - The whole state before the step.
    /// * `input` - What drives the step.
    ///
    /// # Returns
    ///
    /// The base after the step.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::blocks::{BaseProcess, Block, BlockProcess, Component, ComposedProcess, Constant, Joined, Label};
    /// # use estimate::nalgebra::{Matrix1, Matrix2, RowVector2, Vector1};
    /// # struct Position;
    /// # impl Label for Position {
    /// #     const NAME: &'static str = "position";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("forward", "m")];
    /// # }
    /// # struct Bias;
    /// # impl Label for Bias {
    /// #     const NAME: &'static str = "speed bias";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("forward", "m/s")];
    /// # }
    /// # type Place = Block<Position, Vector1<f64>>;
    /// # type State = Joined<Place, Block<Bias, Vector1<f64>>>;
    /// # /// Moves by a measured speed, less its bias.
    /// # struct Move;
    /// # impl BaseProcess<State> for Move {
    /// #     type Base = Place;
    /// #     /// The measured speed in m/s and the time step in s.
    /// #     type Input = (f64, f64);
    /// #     fn time_step(&self, input: &(f64, f64)) -> f64 {
    /// #         input.1
    /// #     }
    /// #     fn transition(&self, state: &State, &(speed, time_step): &(f64, f64)) -> Place {
    /// #         let start = state.block::<Position, _>();
    /// #         Block::new(start + (Vector1::new(speed) - state.block::<Bias, _>()) * time_step)
    /// #     }
    /// #     fn process_noise(&self, _state: &State, &(_, time_step): &(f64, f64)) -> Matrix1<f64> {
    /// #         Matrix1::new(0.01 * time_step)
    /// #     }
    /// # }
    /// # let state: State = Joined::new(Block::new(Vector1::new(1.0)), Block::new(Vector1::new(0.5)));
    /// // Two seconds at 2 m/s, of which 0.5 m/s are bias.
    /// assert_eq!(Move.transition(&state, &(2.0, 2.0)).value().x, 4.0);
    /// ```
    fn transition(&self, state: &S, input: &Self::Input) -> Self::Base;

    /// The covariance of the noise that the step adds to the base.
    ///
    /// # Arguments
    ///
    /// * `state` - The whole state before the step.
    /// * `input` - What drives the step.
    ///
    /// # Returns
    ///
    /// The covariance, in the tangent space of the base.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::blocks::{BaseProcess, Block, BlockProcess, Component, ComposedProcess, Constant, Joined, Label};
    /// # use estimate::nalgebra::{Matrix1, Matrix2, RowVector2, Vector1};
    /// # struct Position;
    /// # impl Label for Position {
    /// #     const NAME: &'static str = "position";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("forward", "m")];
    /// # }
    /// # struct Bias;
    /// # impl Label for Bias {
    /// #     const NAME: &'static str = "speed bias";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("forward", "m/s")];
    /// # }
    /// # type Place = Block<Position, Vector1<f64>>;
    /// # type State = Joined<Place, Block<Bias, Vector1<f64>>>;
    /// # /// Moves by a measured speed, less its bias.
    /// # struct Move;
    /// # impl BaseProcess<State> for Move {
    /// #     type Base = Place;
    /// #     /// The measured speed in m/s and the time step in s.
    /// #     type Input = (f64, f64);
    /// #     fn time_step(&self, input: &(f64, f64)) -> f64 {
    /// #         input.1
    /// #     }
    /// #     fn transition(&self, state: &State, &(speed, time_step): &(f64, f64)) -> Place {
    /// #         let start = state.block::<Position, _>();
    /// #         Block::new(start + (Vector1::new(speed) - state.block::<Bias, _>()) * time_step)
    /// #     }
    /// #     fn process_noise(&self, _state: &State, &(_, time_step): &(f64, f64)) -> Matrix1<f64> {
    /// #         Matrix1::new(0.01 * time_step)
    /// #     }
    /// # }
    /// # let state: State = Joined::new(Block::new(Vector1::new(1.0)), Block::new(Vector1::new(0.5)));
    /// assert_eq!(Move.process_noise(&state, &(2.0, 1.0)), Matrix1::new(0.01));
    /// ```
    fn process_noise(&self, state: &S, input: &Self::Input) -> StateMatrix<Self::Base>;

    /// The derivative of the base after the step with respect to the whole state before it.
    ///
    /// By central differences unless overridden. Write it with [`Contains::set_columns`], one block at a time.
    ///
    /// # Arguments
    ///
    /// * `state` - The whole state before the step.
    /// * `input` - What drives the step.
    ///
    /// # Returns
    ///
    /// A row for each dimension of the base and a column for each of the state.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if the model gives a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::blocks::{BaseProcess, Block, BlockProcess, Component, ComposedProcess, Constant, Joined, Label};
    /// # use estimate::nalgebra::{Matrix1, Matrix2, RowVector2, Vector1};
    /// # struct Position;
    /// # impl Label for Position {
    /// #     const NAME: &'static str = "position";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("forward", "m")];
    /// # }
    /// # struct Bias;
    /// # impl Label for Bias {
    /// #     const NAME: &'static str = "speed bias";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("forward", "m/s")];
    /// # }
    /// # type Place = Block<Position, Vector1<f64>>;
    /// # type State = Joined<Place, Block<Bias, Vector1<f64>>>;
    /// # /// Moves by a measured speed, less its bias.
    /// # struct Move;
    /// # impl BaseProcess<State> for Move {
    /// #     type Base = Place;
    /// #     /// The measured speed in m/s and the time step in s.
    /// #     type Input = (f64, f64);
    /// #     fn time_step(&self, input: &(f64, f64)) -> f64 {
    /// #         input.1
    /// #     }
    /// #     fn transition(&self, state: &State, &(speed, time_step): &(f64, f64)) -> Place {
    /// #         let start = state.block::<Position, _>();
    /// #         Block::new(start + (Vector1::new(speed) - state.block::<Bias, _>()) * time_step)
    /// #     }
    /// #     fn process_noise(&self, _state: &State, &(_, time_step): &(f64, f64)) -> Matrix1<f64> {
    /// #         Matrix1::new(0.01 * time_step)
    /// #     }
    /// # }
    /// # let state: State = Joined::new(Block::new(Vector1::new(1.0)), Block::new(Vector1::new(0.5)));
    /// let jacobian = Move.transition_jacobian(&state, &(2.0, 0.1))?;
    /// assert!((jacobian - RowVector2::new(1.0, -0.1)).norm() < 1e-9);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    fn transition_jacobian(
        &self,
        state: &S,
        input: &Self::Input,
    ) -> Result<MeasurementMatrix<S, Self::Base>, FilterError> {
        central_difference(state, |state: &S| self.transition(state, input))
    }
}

/// The process model of a state of blocks: a base that depends on all of them, and blocks that move by themselves.
///
/// ```math
/// F = \begin{bmatrix} F_{bb} & F_{bo} \\ 0 & F_{oo} \end{bmatrix}, \qquad
/// Q = \begin{bmatrix} Q_b & 0 \\ 0 & Q_o \end{bmatrix}
/// ```
///
/// with $b$ for the base and $o$ for the other blocks, whose $F_{oo}$ and $Q_o$ are block diagonal. The zeros are
/// exact, and the filters skip them.
///
/// It moves the state `Joined<M::Base, R>`, where `P` is the [`BlockProcess`] of `R`.
///
/// # Examples
///
/// ```
/// # use estimate::blocks::{BaseProcess, Block, BlockProcess, Component, ComposedProcess, Constant, Joined, Label};
/// # use estimate::nalgebra::{Matrix1, Matrix2, RowVector2, Vector1};
/// # struct Position;
/// # impl Label for Position {
/// #     const NAME: &'static str = "position";
/// #     const COMPONENTS: &'static [Component] = &[Component::new("forward", "m")];
/// # }
/// # struct Bias;
/// # impl Label for Bias {
/// #     const NAME: &'static str = "speed bias";
/// #     const COMPONENTS: &'static [Component] = &[Component::new("forward", "m/s")];
/// # }
/// # type Place = Block<Position, Vector1<f64>>;
/// # type State = Joined<Place, Block<Bias, Vector1<f64>>>;
/// # /// Moves by a measured speed, less its bias.
/// # struct Move;
/// # impl BaseProcess<State> for Move {
/// #     type Base = Place;
/// #     /// The measured speed in m/s and the time step in s.
/// #     type Input = (f64, f64);
/// #     fn time_step(&self, input: &(f64, f64)) -> f64 {
/// #         input.1
/// #     }
/// #     fn transition(&self, state: &State, &(speed, time_step): &(f64, f64)) -> Place {
/// #         let start = state.block::<Position, _>();
/// #         Block::new(start + (Vector1::new(speed) - state.block::<Bias, _>()) * time_step)
/// #     }
/// #     fn process_noise(&self, _state: &State, &(_, time_step): &(f64, f64)) -> Matrix1<f64> {
/// #         Matrix1::new(0.01 * time_step)
/// #     }
/// # }
/// # let state: State = Joined::new(Block::new(Vector1::new(1.0)), Block::new(Vector1::new(0.5)));
/// use estimate::model::{GaussianProcess, LinearizeProcess};
///
/// let model = ComposedProcess::new(Move, Block::new(Constant));
/// assert_eq!(model.transition(&state, &(2.0, 1.0)).block::<Bias, _>().x, 0.5);
/// let jacobian = model.transition_jacobian(&state, &(2.0, 0.1))?;
/// assert!((jacobian - Matrix2::new(1.0, -0.1, 0.0, 1.0)).norm() < 1e-9);
/// # Ok::<(), estimate::FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComposedProcess<M, P> {
    base: M,
    blocks: P,
}

impl<M, P> ComposedProcess<M, P> {
    /// Puts a base and the other blocks' processes together.
    ///
    /// # Arguments
    ///
    /// * `base` - The [`BaseProcess`].
    /// * `blocks` - The [`BlockProcess`] of the rest: a [`Block`], a [`Joined`] or [`NoBlocks`].
    ///
    /// # Returns
    ///
    /// The process model.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::{ComposedProcess, NoBlocks};
    ///
    /// let model = ComposedProcess::new("a base process", NoBlocks::<f64>::new());
    /// assert_eq!(*model.base(), "a base process");
    /// ```
    pub const fn new(base: M, blocks: P) -> Self {
        Self { base, blocks }
    }

    /// The process of the base.
    ///
    /// # Returns
    ///
    /// The process.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::ComposedProcess;
    ///
    /// assert_eq!(*ComposedProcess::new(1, 2).base(), 1);
    /// ```
    pub const fn base(&self) -> &M {
        &self.base
    }

    /// The processes of the other blocks.
    ///
    /// # Returns
    ///
    /// The process.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::ComposedProcess;
    ///
    /// assert_eq!(*ComposedProcess::new(1, 2).blocks(), 2);
    /// ```
    pub const fn blocks(&self) -> &P {
        &self.blocks
    }
}

impl<S: Manifold, M: BaseProcess<S>, P> ProcessModel<S> for ComposedProcess<M, P>
where
    DefaultAllocator: Allocator<S::Dim>
        + Allocator<<M::Base as Manifold>::Dim>
        + Allocator<<M::Base as Manifold>::Dim, <M::Base as Manifold>::Dim>
        + Allocator<<M::Base as Manifold>::Dim, S::Dim>,
{
    type Input = M::Input;
}

impl<T, A, B, M, P> GaussianProcess<Joined<A, B>> for ComposedProcess<M, P>
where
    T: RealField,
    A: Manifold<Scalar = T, Dim: DimNameAdd<B::Dim>>,
    B: Manifold<Scalar = T>,
    M: BaseProcess<Joined<A, B>, Base = A>,
    P: BlockProcess<B>,
    DefaultAllocator: Allocator<A::Dim>
        + Allocator<B::Dim>
        + Allocator<A::Dim, A::Dim>
        + Allocator<B::Dim, B::Dim>
        + Allocator<A::Dim, DimNameSum<A::Dim, B::Dim>>
        + Allocator<DimNameSum<A::Dim, B::Dim>>
        + Allocator<DimNameSum<A::Dim, B::Dim>, DimNameSum<A::Dim, B::Dim>>,
{
    fn transition(&self, state: &Joined<A, B>, input: &M::Input) -> Joined<A, B> {
        Joined::new(
            self.base.transition(state, input),
            self.blocks.transition(&state.second, &self.base.time_step(input)),
        )
    }

    fn process_noise(&self, state: &Joined<A, B>, input: &M::Input) -> StateMatrix<Joined<A, B>> {
        block_diagonal(
            &self.base.process_noise(state, input),
            &self.blocks.process_noise(&state.second, &self.base.time_step(input)),
        )
    }
}

impl<T, A, B, M, P> LinearizeProcess<Joined<A, B>> for ComposedProcess<M, P>
where
    T: RealField,
    A: Manifold<Scalar = T, Dim: DimNameAdd<B::Dim>>,
    B: Manifold<Scalar = T>,
    M: BaseProcess<Joined<A, B>, Base = A>,
    P: BlockProcess<B>,
    DefaultAllocator: Allocator<A::Dim>
        + Allocator<B::Dim>
        + Allocator<A::Dim, A::Dim>
        + Allocator<B::Dim, B::Dim>
        + Allocator<A::Dim, DimNameSum<A::Dim, B::Dim>>
        + Allocator<DimNameSum<A::Dim, B::Dim>>
        + Allocator<DimNameSum<A::Dim, B::Dim>, DimNameSum<A::Dim, B::Dim>>,
{
    fn transition_jacobian(
        &self,
        state: &Joined<A, B>,
        input: &M::Input,
    ) -> Result<StateMatrix<Joined<A, B>>, FilterError> {
        let base = self.base.transition_jacobian(state, input)?;
        let time_step = self.base.time_step(input);
        let blocks = self.blocks.transition_jacobian(&state.second, &time_step)?;
        let base_states = <A::Dim as DimName>::DIM;
        let mut jacobian = StateMatrix::<Joined<A, B>>::zeros();
        place(&mut jacobian, &base, 0, 0);
        place(&mut jacobian, &blocks, base_states, base_states);
        Ok(jacobian)
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use nalgebra::{Matrix2, Matrix3, SMatrix, SVector, U5, U6, U7, Vector1, Vector2, Vector3};
    use proptest::prelude::*;
    use rand_pcg::Pcg64Mcg;

    use super::*;
    use crate::covariance::{Covariance, Dense};
    use crate::filter::{Filter, Predict, Update};
    use crate::gaussian::{Ekf, Ukf};
    use crate::manifold::axioms;
    use crate::manifold::so2::So2;
    use crate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel, standard_normal};
    use crate::test_models::{Attitude, scalar};

    macro_rules! label {
        ($label:ident, $name:literal, $($component:literal),+) => {
            struct $label;
            impl Label for $label {
                const NAME: &'static str = $name;
                const COMPONENTS: &'static [Component] = &[$(Component::new($component, "")),+];
            }
        };
    }
    label!(Heading, "heading", "about the vertical");
    label!(Position, "position", "north", "east");
    label!(GyroBias, "gyroscope bias", "about the vertical");
    label!(Current, "current", "north", "east");
    label!(Lever, "lever arm", "forward");
    label!(Mount, "mounting", "roll", "pitch", "yaw");

    /// A boat: heading and position, moved by a gyroscope with a bias, a speed and a current.
    type Boat<T> = Joined<Block<Heading, So2<T>>, Block<Position, Vector2<T>>>;
    type Extras<T> = Joined<Joined<Block<GyroBias, Vector1<T>>, Block<Current, Vector2<T>>>, Block<Lever, Vector1<T>>>;
    type State<T> = Joined<Boat<T>, Extras<T>>;

    /// The same state by hand.
    #[derive(Clone, Debug, PartialEq)]
    struct ByHand<T: RealField> {
        heading: So2<T>,
        position: Vector2<T>,
        rest: SVector<T, 4>,
    }

    impl<T: RealField> Manifold for ByHand<T> {
        type Scalar = T;
        type Dim = U7;
        fn boxplus(&self, delta: &SVector<T, 7>) -> Self {
            Self {
                heading: self.heading.boxplus(&delta.fixed_rows::<1>(0).into_owned()),
                position: &self.position + delta.fixed_rows::<2>(1),
                rest: &self.rest + delta.fixed_rows::<4>(3),
            }
        }
        fn boxminus(&self, base: &Self) -> SVector<T, 7> {
            let mut error = SVector::<T, 7>::zeros();
            error
                .fixed_rows_mut::<1>(0)
                .copy_from(&self.heading.boxminus(&base.heading));
            error
                .fixed_rows_mut::<2>(1)
                .copy_from(&(&self.position - &base.position));
            error.fixed_rows_mut::<4>(3).copy_from(&(&self.rest - &base.rest));
            error
        }
    }

    fn by_hand<T: RealField>(state: &State<T>) -> ByHand<T> {
        let current = state.block::<Current, _>();
        ByHand {
            heading: state.block::<Heading, _>().clone(),
            position: state.block::<Position, _>().clone(),
            rest: SVector::from([
                state.block::<GyroBias, _>().x.clone(),
                current.x.clone(),
                current.y.clone(),
                state.block::<Lever, _>().x.clone(),
            ]),
        }
    }

    /// Turn rate, speed and time step.
    type Input<T> = [T; 3];

    /// The heading and position after a step, and their derivatives by heading, bias and current.
    fn sail<T: RealField + Copy>(
        heading: &So2<T>,
        position: &Vector2<T>,
        bias: T,
        current: Vector2<T>,
        &[turn_rate, speed, time_step]: &Input<T>,
    ) -> (So2<T>, Vector2<T>, Vector2<T>) {
        let angle = heading.radians();
        let along = Vector2::new(angle.cos(), angle.sin());
        let turned = heading.boxplus(&Vector1::new((turn_rate - bias) * time_step));
        let moved = position + (along * speed + current) * time_step;
        (turned, moved, Vector2::new(-along.y, along.x) * (speed * time_step))
    }

    struct Sail;
    impl<T: RealField + Copy> BaseProcess<State<T>> for Sail {
        type Base = Boat<T>;
        type Input = Input<T>;
        fn time_step(&self, input: &Input<T>) -> T {
            input[2]
        }
        fn transition(&self, state: &State<T>, input: &Input<T>) -> Boat<T> {
            let (heading, position, _) = sail(
                state.block::<Heading, _>(),
                state.block::<Position, _>(),
                state.block::<GyroBias, _>().x,
                *state.block::<Current, _>(),
                input,
            );
            Joined::new(Block::new(heading), Block::new(position))
        }
        fn process_noise(&self, _state: &State<T>, input: &Input<T>) -> Matrix3<T> {
            Matrix3::identity() * (scalar::<T>(1e-3) * input[2])
        }
        fn transition_jacobian(&self, state: &State<T>, input: &Input<T>) -> Result<SMatrix<T, 3, 7>, FilterError> {
            let (_, _, sideways) = sail(
                state.block::<Heading, _>(),
                state.block::<Position, _>(),
                T::zero(),
                Vector2::zeros(),
                input,
            );
            let one = T::one();
            let zero = T::zero();
            let mut jacobian = SMatrix::zeros();
            <State<T> as Contains<Heading, _>>::set_columns(&mut jacobian, &Vector3::new(one, sideways.x, sideways.y));
            <State<T> as Contains<Position, _>>::set_columns(
                &mut jacobian,
                &nalgebra::Matrix3x2::new(zero, zero, one, zero, zero, one),
            );
            <State<T> as Contains<GyroBias, _>>::set_columns(&mut jacobian, &Vector3::new(-input[2], zero, zero));
            <State<T> as Contains<Current, _>>::set_columns(
                &mut jacobian,
                &(nalgebra::Matrix3x2::new(zero, zero, one, zero, zero, one) * input[2]),
            );
            Ok(jacobian)
        }
    }

    const BIAS_RATE: f64 = 1e-5;
    const CURRENT_VARIANCE: f64 = 0.25;
    const CURRENT_TIME: f64 = 100.0;

    fn blocks_model<T: RealField + Copy>() -> ComposedProcess<Sail, impl BlockProcess<Extras<T>>> {
        ComposedProcess::new(
            Sail,
            Joined::new(
                Joined::new(
                    Block::<GyroBias, _>::new(RandomWalk::new(Vector1::new(scalar::<T>(BIAS_RATE))).unwrap()),
                    Block::<Current, _>::new(
                        GaussMarkov::new(Vector2::repeat(scalar::<T>(0.5)), scalar(CURRENT_TIME)).unwrap(),
                    ),
                ),
                Block::<Lever, _>::new(Constant),
            ),
        )
    }

    struct SailByHand;
    impl<T: RealField + Copy> ProcessModel<ByHand<T>> for SailByHand {
        type Input = Input<T>;
    }
    impl<T: RealField + Copy> GaussianProcess<ByHand<T>> for SailByHand {
        fn transition(&self, state: &ByHand<T>, input: &Input<T>) -> ByHand<T> {
            let [bias, north, east, lever] = state.rest.data.0[0];
            let (heading, position, _) = sail(&state.heading, &state.position, bias, Vector2::new(north, east), input);
            let remaining = (-input[2] / scalar(CURRENT_TIME)).exp();
            ByHand {
                heading,
                position,
                rest: SVector::from([bias, north * remaining, east * remaining, lever]),
            }
        }
        fn process_noise(&self, _state: &ByHand<T>, input: &Input<T>) -> SMatrix<T, 7, 7> {
            let time_step = input[2];
            let base = scalar::<T>(1e-3) * time_step;
            let current =
                scalar::<T>(CURRENT_VARIANCE) * -(-(time_step + time_step) / scalar::<T>(CURRENT_TIME)).exp_m1();
            SMatrix::from_diagonal(&SVector::from([
                base,
                base,
                base,
                scalar::<T>(BIAS_RATE) * time_step,
                current,
                current,
                T::zero(),
            ]))
        }
    }
    impl<T: RealField + Copy> LinearizeProcess<ByHand<T>> for SailByHand {
        fn transition_jacobian(&self, state: &ByHand<T>, input: &Input<T>) -> Result<SMatrix<T, 7, 7>, FilterError> {
            let (_, _, sideways) = sail(&state.heading, &state.position, T::zero(), Vector2::zeros(), input);
            let time_step = input[2];
            let remaining = (-time_step / scalar(CURRENT_TIME)).exp();
            let mut jacobian = SMatrix::identity();
            jacobian[(1, 0)] = sideways.x;
            jacobian[(2, 0)] = sideways.y;
            jacobian[(0, 3)] = -time_step;
            jacobian[(1, 4)] = time_step;
            jacobian[(2, 5)] = time_step;
            jacobian[(4, 4)] = remaining;
            jacobian[(5, 5)] = remaining;
            Ok(jacobian)
        }
    }

    /// The position of an antenna ahead of the boat's centre.
    fn antenna<T: RealField + Copy>(
        heading: &So2<T>,
        position: &Vector2<T>,
        lever: T,
    ) -> (Vector2<T>, SMatrix<T, 2, 7>) {
        let angle = heading.radians();
        let along = Vector2::new(angle.cos(), angle.sin());
        let mut jacobian = SMatrix::zeros();
        jacobian[(0, 0)] = -along.y * lever;
        jacobian[(1, 0)] = along.x * lever;
        jacobian[(0, 1)] = T::one();
        jacobian[(1, 2)] = T::one();
        jacobian[(0, 6)] = along.x;
        jacobian[(1, 6)] = along.y;
        (position + along * lever, jacobian)
    }

    struct Antenna;
    macro_rules! antenna_model {
        ($state:ty, $parts:expr) => {
            impl<T: RealField + Copy> MeasurementModel<$state> for Antenna {
                type Z = Vector2<T>;
            }
            impl<T: RealField + Copy> GaussianMeasurement<$state> for Antenna {
                fn observe(&self, state: &$state) -> Vector2<T> {
                    let (heading, position, lever) = $parts(state);
                    antenna(heading, position, lever).0
                }
                fn measurement_noise(&self, _state: &$state) -> Matrix2<T> {
                    Matrix2::identity() * scalar::<T>(0.04)
                }
            }
            impl<T: RealField + Copy> LinearizeMeasurement<$state> for Antenna {
                fn observation_jacobian(&self, state: &$state) -> Result<SMatrix<T, 2, 7>, FilterError> {
                    let (heading, position, lever) = $parts(state);
                    Ok(antenna(heading, position, lever).1)
                }
            }
        };
    }
    antenna_model!(State<T>, parts);
    antenna_model!(ByHand<T>, parts_by_hand);

    fn parts<T: RealField + Copy>(state: &State<T>) -> (&So2<T>, &Vector2<T>, T) {
        (
            state.block::<Heading, _>(),
            state.block::<Position, _>(),
            state.block::<Lever, _>().x,
        )
    }
    fn parts_by_hand<T: RealField + Copy>(state: &ByHand<T>) -> (&So2<T>, &Vector2<T>, T) {
        (&state.heading, &state.position, state.rest[3])
    }

    fn start<T: RealField + Copy>() -> State<T> {
        Joined::new(
            Joined::new(
                Block::new(So2::from_radians(scalar(0.3))),
                Block::new(Vector2::new(scalar(12.0), scalar(-7.0))),
            ),
            Joined::new(
                Joined::new(
                    Block::new(Vector1::new(scalar(0.01))),
                    Block::new(Vector2::new(scalar(0.2), scalar(-0.1))),
                ),
                Block::new(Vector1::new(scalar(1.5))),
            ),
        )
    }

    /// The bits of a run, by either state and with either filter.
    macro_rules! same_bits {
        ($name:ident, $filter:ident, $scalar:ty) => {
            #[test]
            fn $name() {
                let covariance = Dense::new(SMatrix::<$scalar, 7, 7>::identity() * 0.1).unwrap();
                let mut blocks = $filter::new(start::<$scalar>(), covariance.clone())
                    .unwrap()
                    .with_covariance_reset(false);
                let mut hand = $filter::new(by_hand(&start::<$scalar>()), covariance).unwrap();
                let mut rng = Pcg64Mcg::new(7);
                for step in 0..500_u16 {
                    let turn_rate = standard_normal::<$scalar, _>(&mut rng) * 0.1;
                    let input = [turn_rate, 1.5, 0.1];
                    blocks.predict(&blocks_model(), &input).unwrap();
                    hand.predict(&SailByHand, &input).unwrap();
                    if step % 5 == 0 {
                        let seen = Vector2::new(standard_normal(&mut rng), standard_normal(&mut rng)) * 3.0;
                        blocks.update(&Antenna, &seen).unwrap();
                        hand.update(&Antenna, &seen).unwrap();
                    }
                    assert_eq!(by_hand(blocks.belief().mean()), *hand.belief().mean());
                    assert_eq!(
                        blocks.belief().covariance().dense(),
                        hand.belief().covariance().dense()
                    );
                }
            }
        };
    }
    same_bits!(ekf_has_the_bits_of_a_state_by_hand, Ekf, f64);
    same_bits!(ekf_has_the_bits_of_a_state_by_hand_in_single_precision, Ekf, f32);
    same_bits!(ukf_has_the_bits_of_a_state_by_hand, Ukf, f64);
    same_bits!(ukf_has_the_bits_of_a_state_by_hand_in_single_precision, Ukf, f32);

    #[test]
    fn layout_names_every_row() {
        let names: Vec<_> = State::<f64>::blocks().map(|block| (block.name, block.start)).collect();
        let expected = [
            ("heading", 0),
            ("position", 1),
            ("gyroscope bias", 3),
            ("current", 4),
            ("lever arm", 6),
        ];
        assert_eq!(names, expected);
        let (block, component) = State::<f64>::component_at(5).unwrap();
        assert_eq!((block.name, component.name), ("current", "east"));
        assert_eq!(State::<f64>::component_at(7), None);
        assert_eq!(<State<f64> as Contains<Current, _>>::START, 4);
        assert_eq!(<State<f64> as Contains<Lever, _>>::START, 6);
    }

    #[test]
    fn a_block_can_be_changed() {
        let mut state = start::<f64>();
        state.block_mut::<Lever, _>().x = 9.0;
        assert_eq!(by_hand(&state).rest[3], 9.0);
        state.block_mut::<Heading, _>().clone_from(&So2::from_radians(1.0));
        assert_eq!(by_hand(&state).heading, So2::from_radians(1.0));
    }

    /// The motion alone: the same base, in a state without other blocks.
    #[test]
    fn a_base_runs_without_blocks() {
        struct Turn;
        impl BaseProcess<Joined<Block<Heading, So2<f64>>, NoBlocks<f64>>> for Turn {
            type Base = Block<Heading, So2<f64>>;
            type Input = f64;
            fn time_step(&self, input: &f64) -> f64 {
                *input
            }
            fn transition(
                &self,
                state: &Joined<Block<Heading, So2<f64>>, NoBlocks<f64>>,
                input: &f64,
            ) -> Block<Heading, So2<f64>> {
                state.first.boxplus(&Vector1::new(*input))
            }
            fn process_noise(
                &self,
                _state: &Joined<Block<Heading, So2<f64>>, NoBlocks<f64>>,
                input: &f64,
            ) -> nalgebra::Matrix1<f64> {
                nalgebra::Matrix1::new(*input)
            }
        }
        let state = Joined::new(Block::new(So2::from_radians(0.0)), NoBlocks::new());
        let mut filter = Ekf::new(state, Dense::new(nalgebra::Matrix1::new(1.0)).unwrap()).unwrap();
        filter
            .predict(&ComposedProcess::new(Turn, NoBlocks::new()), &0.5)
            .unwrap();
        assert!((filter.belief().mean().block::<Heading, _>().radians() - 0.5).abs() < 1e-12);
        assert!((filter.belief().covariance().dense().x - 1.5).abs() < 1e-9);
    }

    #[test]
    fn reset_is_exact_beside_a_part_that_does_not_know_its_own() {
        type Mixed = Joined<Block<Mount, Attitude<f64>>, Block<Position, Vector2<f64>>>;
        let state: Mixed = Joined::new(Block::new(Attitude::identity()), Block::new(Vector2::new(1e12, -1e12)));
        let correction = SVector::<f64, 5>::from([0.4, -0.2, 0.7, 3.0, 4.0]);
        let reset: SMatrix<f64, 5, 5> = state.reset_jacobian(&correction).unwrap();
        assert_eq!(reset.fixed_view::<2, 2>(3, 3), Matrix2::identity());
        assert_eq!(reset.fixed_view::<2, 3>(3, 0), nalgebra::Matrix2x3::zeros());
        assert_eq!(reset.fixed_view::<3, 2>(0, 3), nalgebra::Matrix3x2::zeros());
        let rotation = correction.fixed_rows::<3>(0).into_owned();
        let expected = central_difference(&rotation, |delta: &Vector3<f64>| state.first.boxplus(delta)).unwrap();
        assert!((reset.fixed_view::<3, 3>(0, 0) - expected).norm() < 1e-9);
        assert_eq!(<Mixed as Manifold>::Dim::DIM, U5::DIM);
    }

    #[test]
    fn a_bad_setting_is_refused() {
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(RandomWalk::new(Vector1::new(bad)), Err(FilterError::InvalidArgument));
            assert_eq!(
                GaussMarkov::new(Vector1::new(bad), 1.0),
                Err(FilterError::InvalidArgument)
            );
            assert_eq!(
                GaussMarkov::new(Vector1::new(1.0), bad),
                Err(FilterError::InvalidArgument)
            );
        }
        // Its square overflows.
        assert_eq!(
            GaussMarkov::new(Vector1::new(1e200), 1.0),
            Err(FilterError::InvalidArgument)
        );
    }

    #[test]
    fn a_failing_model_is_an_error() {
        let model = blocks_model::<f64>();
        let result = model.transition_jacobian(&start(), &[f64::NAN, f64::NAN, f64::NAN]);
        // The Jacobian by hand passes the NaN on, and the filter refuses it.
        assert!(result.is_ok());
        let mut filter = Ekf::new(start(), Dense::new(SMatrix::identity()).unwrap()).unwrap();
        let before = filter.clone();
        assert_eq!(filter.predict(&model, &[f64::NAN; 3]), Err(FilterError::NonFinite));
        assert_eq!(filter, before);
    }

    proptest! {
        #[test]
        fn axioms_hold(
            from in prop::array::uniform7(-1.0..1.0_f64),
            to in prop::array::uniform7(-1.0..1.0_f64),
            delta in prop::array::uniform7(-1.0..1.0_f64),
        ) {
            let base = start::<f64>().boxplus(&SVector::from(from));
            let target = start::<f64>().boxplus(&SVector::from(to));
            axioms::check(&base, &target, &SVector::from(delta), 1e-12)?;
        }

        /// A step made in two parts does what one step does.
        #[test]
        fn time_steps_can_be_split(first in 0.0..50.0_f64, second in 0.0..50.0_f64, value in -3.0..3.0_f64) {
            let markov = GaussMarkov::new(Vector1::new(2.0), 20.0)?;
            let walk = RandomWalk::new(Vector1::new(0.3))?;
            let block = Vector1::new(value);
            let whole = first + second;
            let halfway = markov.transition(&block, &first);
            prop_assert!((markov.transition(&halfway, &second) - markov.transition(&block, &whole)).norm() < 1e-12);
            let together = |first: f64, second: f64, remaining: f64| remaining * remaining * first + second;
            let noise = |step: f64| markov.process_noise(&block, &step).x;
            let split = together(noise(first), noise(second), markov.remaining(&second));
            prop_assert!((split - noise(whole)).abs() < 1e-12 * (1.0 + split));
            let noise = |step: f64| walk.process_noise(&block, &step).x;
            let split = together(noise(first), noise(second), 1.0);
            prop_assert!((split - noise(whole)).abs() < 1e-12 * (1.0 + split));
        }

        #[test]
        fn jacobian_by_hand_matches_central_differences(
            offset in prop::array::uniform7(-1.0..1.0_f64),
            turn_rate in -1.0..1.0_f64,
            time_step in 0.01..2.0_f64,
        ) {
            let state = start::<f64>().boxplus(&SVector::from(offset));
            let input = [turn_rate, 1.5, time_step];
            let model = blocks_model::<f64>();
            let expected = central_difference(&state, |state: &State<f64>| model.transition(state, &input))?;
            let jacobian = model.transition_jacobian(&state, &input)?;
            prop_assert!((jacobian - expected).norm() < 1e-7);
            // The zeros are zeros, so that the filters skip them.
            prop_assert_eq!(jacobian.iter().filter(|entry| **entry != 0.0).count(), 12);
        }
    }

    #[test]
    fn block_diagonal_of_different_sizes() {
        let whole: SMatrix<f64, 6, 6> = block_diagonal(&Matrix2::repeat(1.0), &nalgebra::Matrix4::repeat(2.0));
        assert_eq!(whole.sum(), 4.0 + 32.0);
        assert_eq!(whole[(2, 1)], 0.0);
        assert_eq!(U6::DIM, whole.nrows());
    }
}
