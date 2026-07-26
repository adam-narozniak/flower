Partitioner architecture: problems and design options
=====================================================

Status
------

This document is a design proposal, not an accepted API and not an
implementation plan that has already been approved. It records the current
problems, compares several possible directions, and recommends a boundary to
prototype before configuration or cache functionality is added.

The analysis deliberately starts from the semantics Flower Datasets needs. It
does not assume that the current mutable ``Partitioner`` abstraction, its
one-time dataset assignment, or its private state should survive.

Decision in brief
-----------------

Separate three facts that the current objects combine:

``Partitioner recipe``
    Stable user intent: the algorithm and all behavior-affecting parameters,
    including effective defaults.

``Prepared dataset and descriptor``
    The ordered, post-preprocessing input against which a recipe is evaluated,
    plus immutable metadata describing its schema and available identity
    evidence. The descriptor is not a data handle and cannot materialize a
    partition by itself.

``Partition plan``
    The realized, dataset-specific selections produced by the algorithm,
    together with the provenance needed to validate or reproduce them.

The recommended execution model is:

.. code-block:: text

   human or program
          |
          v
   declarative recipe + prepared dataset
                    |
                    | plan()
                    v
          immutable partition plan
                    |
   same prepared dataset + plan
                    |
                    | materialize(partition_id)
                    v
             dataset partition

A dataset must participate when a plan is created, but a recipe does not need
to be permanently or mutably *bound* to it. ``FederatedDataset`` can remain the
deep, convenient facade that loads, prepares, plans, and materializes lazily.
An optional runtime view may hold a prepared dataset and its validated plan for
efficient repeated access, but that view is not the serialized recipe and is
not the cache identity.

This boundary reduces coordination obligations between constructor names,
private fields, lazy flags, FDS call order, persistence, and future backends. It
also reduces information opacity: users can inspect intent without triggering
dataset loading, and they can distinguish a repeatable recipe from an exact
realized result.

Scope
-----

This proposal covers:

* the semantic responsibilities of partitioners and ``FederatedDataset``;
* whether dataset binding is necessary;
* horizontal and vertical partitioning under one conceptual model;
* inspectable, human-authored, and machine-generated configuration;
* the future boundary for exact plan persistence and caching;
* custom partitioners and non-portable callables;
* a migration sequence that can be reviewed in small pull requests.

This proposal does **not**:

* implement the redesign;
* add configuration loading or saving;
* add an index cache;
* choose a final configuration syntax or validation dependency;
* add NumPy, PyTorch, list, dictionary, or custom backends;
* promise source compatibility for a future major release.

Current architecture
--------------------

The present API has a useful simple surface:

.. code-block:: python

   partitioner = DirichletPartitioner(
       num_partitions=10,
       partition_by="label",
       alpha=0.5,
   )
   fds = FederatedDataset(
       dataset="cifar10",
       partitioners={"train": partitioner},
   )
   partition = fds.load_partition(3)

Its simplicity currently depends on temporal and private conventions:

* ``Partitioner`` owns a mutable ``Dataset | None`` and permits assignment only
  once. The same object therefore represents both algorithm parameters and a
  dataset-specific execution.
* ``FederatedDataset.partitioners`` is a property whose access may download,
  shuffle, preprocess, validate, and bind every configured split.
* FDS retains historical identity pairs for a partitioner and a dataset. This
  compensates for partitioners such as ``ShardPartitioner`` that replace their
  own ``_dataset`` while preparing a plan.
* Most horizontal partitioners lazily create
  ``partition_id -> row indices``. IID delegates directly to
  ``Dataset.shard`` instead, while vertical partitioners create ordered column
  lists.
* ``num_partitions`` sometimes returns constructor metadata and sometimes
  causes dataset-dependent planning. Natural-ID partition counts cannot be
  known before data is inspected.
* constructor input, normalized input, derived data, an RNG instance, and a
  cached plan coexist on the same object. Some implementations overwrite
  constructor-like fields while validating or planning.
* validation is divided among construction, dataset assignment, first plan
  creation, and partition loading. Equivalent invalid partition IDs can raise
  different exception types.
* metrics receive a bound ``Partitioner`` and read both its dataset and its
  partitions. This assumes a row-oriented partition containing the requested
  column.

These are not merely naming differences. They make configuration and caching
unsafe to add mechanically because it is unclear which state is intent, which
is derived, which dataset the state describes, and which operations may run
when state is inspected.

Intentional differences to preserve
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Consistency must not erase real semantic differences:

* Horizontal plans select rows; vertical plans select columns.
* Some algorithms know their partition count from the recipe; natural
  partitioners derive it from data.
* Some strategies require a categorical column, some require a natural-ID
  column, and vertical strategies require an ordered schema.
* A strategy may intentionally permit dropped rows, shared columns, empty
  partitions, or repeated selections. These policies must be explicit per
  strategy rather than assumed by a base class.
* Dataset-dependent validation can only happen after FDS preprocessing because
  preprocessing may change splits, rows, columns, or names.

Abstraction leaks to remove
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following differences are lifecycle leaks rather than useful variation:

* reading a property can perform network and expensive computation;
* a reusable algorithm description becomes unusable after one dataset
  assignment;
* constructor intent can be overwritten by normalized or computed values;
* random generator consumption depends on object history;
* cached row indices have no explicit input coordinate system;
* internal readiness flags are repeated across subclasses;
* some direct and downstream workflows need a dummy ``load_partition(0)`` call
  to establish the temporal state expected by another API;
* metrics and FDS depend on temporal lifecycle behavior and unstated row/schema
  assumptions;
* returning the same ``Dataset`` type hides whether a realized result selected
  rows or columns and whether downstream operations are semantically valid.

Downstream evidence
-------------------

The historical experiments were treated as prototypes, not as requirements.
The reviewable Flower evidence is pinned to:

* `fds-add-partitioner-config at
  ae4e1b135f0413916099560d333dac4fbf470ad5
  <https://github.com/adam-narozniak/flower/commit/ae4e1b135f0413916099560d333dac4fbf470ad5>`_,
  principally ``partitioner/partitioner.py``, ``partitioner/utils.py``, and
  ``partitioner/yaml_utils.py``;
* `fds-add-partition-id-to-indices-property at
  782f9e62fa10ae5828f9eaad87c7337b21ff5c21
  <https://github.com/adam-narozniak/flower/commit/782f9e62fa10ae5828f9eaad87c7337b21ff5c21>`_,
  across the base and concrete partitioners;
* the `ShardPartitioner input-coordinate correction at
  e72e63667f9e92f48eb5006dc99af1550188a177
  <https://github.com/adam-narozniak/flower/commit/e72e63667f9e92f48eb5006dc99af1550188a177>`_;
* the `vertical naming and normalization experiment at
  93bae635cecac32fc7642beeb9181bec3b5b98e6
  <https://github.com/adam-narozniak/flower/commit/93bae635cecac32fc7642beeb9181bec3b5b98e6>`_.

Two additional ``flower-old`` snapshots, ``fds-configs-playground`` at
``31b1601f956141e526eaf532549b22534da79c6c`` and
``fds-expose-natural_id_to_partition_id`` at
``7893391a91bae0311bc278ea31327575981aa2cd``, were inspected locally but are not
advertised by either Flower GitHub remote. They are background only, not
independently reviewable evidence.

The downstream observations below come from the private
``adam-narozniak/FL-heterogeneity`` snapshot
``d62a5aeedcdaa6a0b245daa7bb9352ec66e20b71``, principally
``configs/fds_configs.py``, ``configs/partitioner_configs.py``,
``configs/metrics_configs.py``, ``configs/class_constrained.py``, and
``heterogeneity/experiments.py``. Repository access is required, the moving
``fl-pipeline`` branch is not the citation, and the recommendation does not
depend on this secondary evidence.

Two prototype ideas remain valid:

#. The recipe should be inspectable and persistable without its dataset.
#. The exact realized assignment should optionally be retained so an expensive
   or random result can be reused and an experiment can be replayed exactly.

The prototype mechanisms should be rejected:

Private reflection
    ``inspect.signature`` inferred that a constructor parameter ``foo`` lived
    in ``_foo``. A private rename therefore changed the persistent format, a
    missing field was silently omitted, and normalized runtime state could be
    mistaken for user intent.

Executable configuration
    A Hydra ``_target_`` named ``module.Class.from_config``. Loading the file
    imported and invoked Python code, coupled old files to module paths, and
    made an untrusted research artifact an arbitrary-code-execution boundary.

Private cache restoration
    Deserialization assigned ``_partition_id_to_indices`` and set
    ``_partition_id_to_indices_determined``. This bypassed public validation
    and required every subclass to share a private boolean protocol.

Unidentified assignments
    Saved indices were not tied to the exact prepared dataset, row order,
    preprocessing, algorithm version, or schema. Valid integers could
    therefore be silently applied to the wrong data.

Mixed config and result I/O
    Saving a config included indices by default, so an apparently descriptive
    operation could require a bound dataset and execute all partitioning. The
    YAML and JSON files were written separately, without a checksum or atomic
    manifest publication.

The FL-heterogeneity runner exposes the practical cost of the current boundary:

* dataset metadata such as ``label_name``, ``features_name``, and
  ``partition_by`` is mixed with FDS constructor arguments and then removed
  before construction;
* the runner branches on concrete partitioner classes to inject or translate
  parameters;
* ``InnerDirichletPartitioner`` sweeps temporarily replace logical
  ``sigma``/``num_partitions`` parameters with generated
  ``partition_sizes``, then mutate the configuration back for reporting;
* metric configuration is mutated globally to inject the dataset's label
  column;
* ``fds.load_partition(0)`` is called only to establish binding before a metric
  can inspect the partitioner;
* custom partitioners copy Flower's private index mapping and readiness flag.

The runner consequently needs to know dataset schema, partitioner constructor
details, FDS binding order, metric lifecycle, generated parameters, and result
identity. That poor locality of reasoning is the central downstream problem to
solve.

Design requirements
-------------------

The redesign should satisfy these invariants before file formats are added.

Recipe invariants
~~~~~~~~~~~~~~~~~

#. Creating, inspecting, cloning, encoding, or decoding a recipe performs no
   dataset access and no partitioning.
#. A recipe preserves all effective behavior-affecting parameters. Defaults are
   materialized before canonical hashing so a future default change does not
   silently reinterpret an old experiment.
#. Constructor intent is not overwritten by normalization, validation, or
   planning.
#. Python representation and a public parameter API make the effective
   arguments discoverable without inspecting private attributes.
#. Recipe validation rejects unknown types and fields rather than silently
   ignoring likely mistakes.

Planning invariants
~~~~~~~~~~~~~~~~~~~

#. Planning is the explicit dataset-dependent operation.
#. A deterministic recipe produces the same plan when evaluated against the
   same prepared input and compatible algorithm implementation.
#. A plan always has an exact partition count. A recipe exposes a requested
   count only when that value is actually part of its intent.
#. Every selector addresses the exact prepared input coordinate system.
   ``ShardPartitioner``, for example, must translate a sort permutation back
   to input positions rather than make cached positions implicitly refer to an
   internal replacement dataset.
#. A plan need not expand every selection to an ``O(num_rows)`` index array.
   It may use validated compact selectors such as ranges, contiguous-shard
   formulas, or permutations when those representations preserve the exact
   ordering and selection semantics.
#. Randomness is initialized for planning from recorded intent, not from a
   generator whose state depends on earlier method calls. If ``seed=None``
   requests fresh entropy, the concrete randomness is recorded in the plan.
   The plan can still be replayable even though recipe-only recomputation is
   deliberately nondeterministic.
#. The plan's selector variant determines its axis and records its selection
   semantics. Row, column, and natural-ID metadata are not forced through one
   mutable dictionary type.

Materialization invariants
~~~~~~~~~~~~~~~~~~~~~~~~~~

#. Materialization applies a validated selector to the same prepared input
   described by the plan.
#. Partition-ID validation has one public contract.
#. A backend adapter reports unsupported semantics explicitly. For example, a
   logical zero-column vertical selection could retain its row domain, while
   the current Hugging Face adapter materializes that selection with zero
   rows. Retaining the logical row domain would be a deliberate contract change
   whose adapter behavior and migration need regression tests; a materializer
   must not silently claim the two meanings are identical.
#. Repeated loading does not mutate recipe or plan state.

Configuration invariants
~~~~~~~~~~~~~~~~~~~~~~~~

#. The canonical model is strict, tagged, versioned, and composed only of
   portable data values.
#. Parsing, migrating, and strictly validating canonical data does not resolve
   arbitrary import paths or execute file-selected code. Instantiating an
   explicitly allowed installed plugin is a separate trusted-code operation.
#. A schema version, stable strategy type ID, and explicit migrations insulate
   stored experiments from private refactors and public field renames.
#. A serialized FDS describes a source and preparation recipe, not a live
   ``Dataset`` or ``DatasetDict`` object.
#. Credentials, access tokens, and process-local cache paths are runtime inputs,
   not persisted research configuration.
#. Arbitrary callable preprocessors or strategies remain usable as explicit
   Python escape hatches, but are non-portable and non-cacheable unless a
   trusted provider supplies a stable ID, version, parameter schema, and codec.

Plan persistence and cache invariants
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

#. A saved plan is a reproducibility artifact. A cache is only a policy for
   finding and reusing such artifacts.
#. The cache key includes validated recipe identity, prepared-input identity,
   preprocessing and order identity, stable strategy and algorithm compatibility
   identities, plan format, and concrete randomness.
#. A Hugging Face fingerprint can contribute to input identity, but no
   backend-private fingerprint becomes the universal Flower contract.
#. A descriptor states the strength of its identity evidence. Exact cross-run
   reuse requires sufficient evidence; weaker backend or caller assertions
   downgrade the guarantee or disable persistent reuse.
#. Plan reuse validates row count, ordered schema, selector bounds, partition
   IDs, checksums, and the strategy's overlap/coverage policy.
#. Metadata and large selectors may use different safe formats, but a manifest
   is published last, referenced artifacts are checksummed, and references are
   manifest-relative or explicit URIs with one loader-independent resolution
   rule.
#. Publication uses immutable content-addressed blobs and atomically replaces
   only a manifest or pointer. A blob referenced by an older manifest is never
   overwritten. An opportunistic lookup treats missing or corrupt artifacts as
   cache misses. Explicit plan loading or replay fails precisely instead of
   silently recomputing a different result.

Possible directions
-------------------

Direction A: retrofit the current stateful objects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep one-time dataset assignment and lazy private maps. Add a standardized
parameter API, explicit state names, and ``to_config``/``from_config`` methods.

Benefits
    This has the smallest immediate migration and preserves direct
    ``partitioner.dataset = dataset`` usage.

Implications
    Recipe and execution state still share one object. Reuse, cloning,
    concurrency, cache invalidation, and side-effect-free inspection remain
    difficult. Every serializer must reliably exclude bound data, generators,
    normalized state, and cached plans. FDS still needs identity bookkeeping
    around mutable partitioners.

Assessment
    Suitable only as a compatibility bridge. It reduces naming inconsistency
    but leaves the main coordination obligations intact.

Direction B: introduce an explicit dataset-bound session
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Make a recipe immutable and return a new ready object:

.. code-block:: python

   recipe = DirichletPartitioner(...)
   partitioned = recipe.bind(dataset)
   partition = partitioned.load_partition(3)

The session owns the dataset association and computed plan. The recipe remains
reusable and serializable.

Benefits
    Lifecycle becomes explicit, no recipe mutation is required, and direct
    standalone use remains convenient. Metrics can consume a ready session
    without dummy calls.

Implications
    A public ``BoundPartitioner`` risks becoming another broad abstraction that
    combines planning, dataset ownership, materialization, and caching. The
    word "binding" can also obscure whether the operation computes a plan,
    validates an imported plan, or merely retains a reference. Sessions must
    remain runtime-only and must not become the serialized object.

Assessment
    A useful convenience facade, but not a sufficient fundamental model.

Direction C: recipe, plan, and materializer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Treat a partitioner as a strategy recipe. Planning consumes a prepared dataset
and returns an immutable, backend-neutral plan. Materialization is a separate
operation:

.. code-block:: python

   recipe = DirichletPartitioner(...)
   plan = recipe.plan(dataset)
   partition = materialize(dataset, plan, partition_id=3)

``FederatedDataset`` orchestrates these operations and can retain a private
runtime view for efficient repeated loads.

Benefits
    Intent, realized result, and data access each have one owner. Configuration
    is naturally side-effect free; exact plans are naturally persistable;
    cache identity has explicit inputs; row and column selection can be tagged
    variants; backend adapters can materialize the same conceptual plan.

Implications
    This is the largest change to the partitioner contract and requires a
    compatibility layer. The plan schema, input identity, callable policy, and
    selector invariants must be designed before broad migration. Exposing every
    internal helper as a public class would create excessive interface burden,
    so the implementation should keep the number of public concepts small.

Assessment
    Recommended as the fundamental model.

Direction D: a declarative end-to-end workflow graph
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Represent source loading, preprocessing, schema roles, partitioning, metrics,
and output as a general configuration graph, similar to a workflow engine.

Benefits
    It can express complete experiments and eliminate much caller-side wiring.

Implications
    It introduces a plugin framework, dependency graph, resolver, execution
    engine, security model, and broad configuration language before the
    partitioning boundary is stable. It would duplicate capabilities of
    established experiment and workflow systems and produce a very large,
    difficult-to-review change.

Assessment
    Reject for the library core now. Flower Datasets should expose composable
    recipes and artifacts that external experiment systems can consume.

Comparison
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 23 16 16 16 16 13

   * - Direction
     - Pure recipe
     - First-class plan
     - Future backends
     - Migration cost
     - Verdict
   * - A. Stateful retrofit
     - Partial
     - No
     - Weak
     - Low
     - Bridge only
   * - B. Bound session
     - Yes
     - Partial
     - Moderate
     - Moderate
     - Convenience
   * - C. Plan pipeline
     - Yes
     - Yes
     - Strong
     - High
     - Recommend
   * - D. Workflow graph
     - Yes
     - Yes
     - Strong
     - Very high
     - Defer

Recommended target
------------------

Public concepts should remain few and deep
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The semantic separation does not require a public ``FooConfig``,
``FooPlanner``, ``FooPlanBuilder``, and ``FooMaterializer`` for every
partitioner. A reasonable target has three principal public concepts:

``Partitioner`` or ``PartitionerRecipe``
    An immutable, introspectable strategy description. Whether the existing
    name is retained is a migration decision.

``PartitionPlan``
    An immutable realized value with tagged selector variants and provenance.
    Advanced users can inspect or persist it.

``FederatedDataset``
    The common facade. It owns source loading, preprocessing, per-split
    planning, optional plan reuse, and backend materialization.

Backend adapters, registry resolution, canonical encoding, and runtime sessions
should be deep internal modules unless users need to implement a stable
extension protocol.

No permanent mutable binding
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The redesign should not expose ``dataset`` as a set-once property on the recipe.
Data association is required only for planning and materialization.

For standalone ergonomics, a convenience operation may return a runtime
``PartitionedDataset``:

.. code-block:: python

   partitioned = recipe.partition(dataset)
   partitioned.load_partition(3)
   partitioned.plan

Conceptually this is ``plan`` plus ``materialize``. It is not a fourth
persistent identity, and users should not serialize it as a Python object.
This answers the binding question directly: **the relationship is necessary
during execution; mutable object binding is not**.

Axes and selector variants
~~~~~~~~~~~~~~~~~~~~~~~~~~

A plan should contain an explicit selector variant, for example:

``RowSelectionPlan``
    Each partition ID maps to an ordered row selector in the prepared input.
    A selector may be explicit positions or an equivalent compact form. The
    plan declares its coverage, overlap, duplicate, and ordering policy.

``ColumnSelectionPlan``
    Each partition ID maps to ordered column names or stable column IDs. Shared,
    dropped, and active-party outcomes are resolved into the final ordered
    selections. The input row domain remains explicit even for an empty column
    selection.

Natural-ID mappings are metadata associated with a row plan, not a reason to
make every partitioner's public result a mutable index dictionary.

Do not generalize to arbitrary cell or hybrid selections until a concrete use
case exists. A tagged union can evolve without pretending row and column plans
are operationally identical.

Dataset schema ownership
~~~~~~~~~~~~~~~~~~~~~~~~

Concrete columns such as ``label``, ``writer_id``, image features, shared
features, and active-party features belong to the prepared dataset's schema and
the experiment recipe. They should not be hardcoded as a universal y-axis in
FDS.

Strategies should declare the column capabilities they require. A recipe may
refer directly to a concrete column or, in a future dataset-recipe layer, to an
explicit caller-defined role. Role resolution must happen after preprocessing,
and an effective run manifest must record the resolved concrete columns.

This keeps reusable algorithm parameters separate from dataset-specific schema
without introducing an implicit global meaning for ``target``. An experiment
layer may share explicit resolved roles between strategies and metrics, but a
metric still declares the concrete column or capability it measures: the
partitioning column is not necessarily the metric column.

Partition counts and lifecycle
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The recipe may expose ``requested_num_partitions`` when configured. The plan
always exposes exact ``num_partitions``. A single property should not sometimes
be cheap metadata and sometimes trigger dataset loading.

The lifecycle should be explicit:

#. Parse and validate portable recipe structure.
#. Load and prepare a dataset split.
#. Validate strategy requirements against the prepared schema and data.
#. Create or load and validate a plan.
#. Materialize requested partitions.

FDS may keep steps 2 through 5 lazy, but its properties should not disguise
them. Methods that may perform I/O or planning should say so.

Configuration model
~~~~~~~~~~~~~~~~~~~

Configuration is an encoding of the recipe, not serialization of a live Python
object. The canonical data model should have:

* an application ``schema_version``;
* a stable discriminator such as ``type = "dirichlet"``;
* strict, documented fields;
* all effective defaults;
* explicit per-version migrations;
* canonical, deterministic representation for hashing;
* generated JSON Schema or equivalent editor/tooling metadata.

An illustrative representation is:

.. code-block:: json

   {
     "schema_version": 1,
     "type": "dirichlet",
     "num_partitions": 10,
     "partition_by": "label",
     "alpha": 0.5,
     "min_partition_size": 10,
     "self_balancing": false,
     "shuffle": true,
     "seed": 42
   }

The example is not a commitment to JSON or these exact names. JSON, TOML, and a
safe YAML subset can be presentation formats over the same validated model.
Flower's core TOML usage is a useful local precedent; JSON has standardized
JSON Schema tooling and RFC 8785 canonicalization. Syntax should be chosen after
the semantic schema, not before it.

The canonicalization pipeline must be explicit:

.. code-block:: text

   parse
     -> select schema version
     -> migrate
     -> strict validation
     -> materialize defaults
     -> normalize portable values
     -> canonicalize
     -> hash

The common model must reject values that the supported syntaxes cannot
normalize identically, including non-finite floating-point values, non-string
mapping keys, and language-specific object tags.

Normalization must preserve schema meaning, not merely source-language numeric
types. The current ``VerticalSizePartitioner``, for example, interprets
``list[int]`` as column counts and ``list[float]`` as fractions. An untagged
``[1]``/``[1.0]`` union is unsafe because RFC 8785 canonicalizes both numbers
as ``1``. The portable model must normalize them to distinct tagged variants
before canonicalization, for example:

.. code-block:: text

   {"kind": "column-counts", "values": [1]}
   {"kind": "fractions", "values": [1]}

The discriminator, not the spelling of the number, preserves the semantic
difference. Mixed or otherwise ambiguous numeric variants should fail strict
validation.

Scikit-learn's estimator discipline is a useful Python precedent: constructor
parameters are retained unchanged, are discoverable through a public parameter
API, and are separated from fitted state. Flower should adopt that discipline
without adopting pickle-based object persistence.

Dataclasses can implement immutable values, and Pydantic-style discriminated
unions can provide runtime validation and JSON Schema. Pydantic requires
explicit strict validation and unknown-field rejection; a discriminated union
alone provides neither. The library choice is not architectural: a dependency
and performance spike should compare a small explicit codec with a validation
library before implementation.

Configuration security and extensions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Canonical files must never contain a raw ``_target_`` or importable callable
chosen by the file. Built-ins use stable closed type IDs. Decoding and
instantiation are different trust boundaries:

.. code-block:: python

   spec = decode_and_validate(data)  # Pure data; never imports
   recipe = registry.instantiate(
       spec,
       allowed_plugins={"acme.temporal"},
   )  # Explicit trusted-code boundary

Third-party partitioners can use a namespaced ID resolved by a registry owned
by trusted installed code. Python package entry points are a standard discovery
mechanism, but loading an installed plugin still executes code and is not a
sandbox. Registry collisions must fail. Plugin-independent envelope validation
happens before instantiation; validation requiring a provider's schema happens
only after the caller explicitly allows and loads that trusted provider.

Arbitrary lambdas, closures, live class objects, and callable preprocessors
remain useful in Python. Their recipe export should fail with a precise path
and explanation. A portable extension requires a stable registered strategy or
preprocessor ID, semantic version, declarative parameter schema, and data-only
encoder. A generic codec must not smuggle callable code into the artifact.
Pickle and cloudpickle are not portable configuration formats.

FDS recipes
~~~~~~~~~~~

A portable FDS recipe can describe:

* a registered dataset source and immutable revision when available;
* source arguments that are portable values;
* row shuffle and seed;
* declarative preprocessing operations;
* per-split partitioner recipes;
* optional explicit schema roles or column metadata.

It cannot automatically describe an arbitrary in-memory object or callable.
Those inputs remain valid runtime-only sources. Export must report which path
is non-portable rather than guessing a module name or embedding code.

Flower Datasets need not become a workflow or parameter-sweep engine. An
experiment system that derives a partitioner recipe should record its logical
source parameters, generated values, derivation seed/input identity, and the
final canonical effective recipe. That preserves both author intent and the
actual request without mutating one dictionary back and forth.

Source credentials and machine-local performance settings should be injected
at runtime or represented by explicit secret references. They must not be
written into research artifacts by default.

Realized plan and provenance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Recipe recomputation, exact plan replay, and cache reuse are different
guarantees:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Guarantee
     - Requires
     - Does not establish
   * - Recipe recomputation
     - Effective recipe, compatible algorithm and RNG, and prepared input
     - The same result after an algorithm, RNG, or input change
   * - Exact plan replay
     - Retained selectors and a prepared input matching the plan's declared
       identity guarantee
     - That the result can be recomputed from the recipe alone
   * - Cache reuse
     - A policy that finds a plan and validates every identity and compatibility
       requirement
     - Research reproducibility unless the retained plan is also preserved

A seed alone is not sufficient across dataset revisions or algorithm/RNG
changes. NumPy explicitly does not give ``Generator`` a general bit-stream
compatibility guarantee, and its default bit generator may change.

A prepared-dataset descriptor should classify its identity evidence, for
example as a verified content digest, immutable source revision, backend
fingerprint, caller assertion, or session-only identity. Adapters must define
which guarantees each class supports. A weak fingerprint can still aid
same-environment caching, but must not be presented as proof of exact content or
ordering across runs.

An illustrative plan manifest is:

.. code-block:: json

   {
     "plan_version": 1,
     "recipe": {
       "schema_version": 1,
       "type": "dirichlet",
       "num_partitions": 10,
       "partition_by": "label",
       "alpha": 0.5,
       "min_partition_size": 10,
       "self_balancing": false,
       "shuffle": true,
       "seed": 42
     },
     "recipe_digest": "sha256:...",
     "prepared_dataset": {
       "backend": "huggingface",
       "identity_kind": "datasets-fingerprint",
       "identity_strength": "backend-fingerprint",
       "identity": "...",
       "num_rows": 50000,
       "ordered_schema_digest": "sha256:...",
       "preparation_digest": "sha256:..."
     },
     "implementation": {
       "provider": "flwr-datasets",
       "strategy": "dirichlet",
       "package_version": "x.y.z",
       "algorithm_version": 1
     },
     "randomness": {
       "provider": "numpy",
       "generator_api": "Generator",
       "generator_compatibility": "numpy-2.3.1",
       "bit_generator": "PCG64",
       "resolved_seed": 42
     },
     "selector": {
       "type": "row-indices",
       "num_partitions": 10,
       "ordering": "explicit",
       "coverage": "complete",
       "overlap": "forbidden",
       "duplicates": "forbidden",
       "artifact": {
         "format": "arrow-ipc",
         "format_version": 1,
         "path": "blobs/sha256-....arrow",
         "sha256": "..."
       }
     }
   }

The example embeds the effective recipe so the manifest explains what was
requested; a checksummed manifest-relative recipe artifact could serve the same
purpose. One selector discriminator determines the plan variant, so a second
``axis`` field cannot contradict it.

The exact fields and storage format require a separate design. JSON is
appropriate for small metadata and column selectors. Compact selector variants
can represent ranges or contiguous shards without an explicit index per row.
Arrow IPC is a strong candidate for large, typed, backend-neutral row
selections. NumPy ``.npy`` with ``allow_pickle=False`` is a possible
Python-specific optimization. Pickle-backed object arrays are excluded.

``algorithm_version`` is a strategy compatibility contract, not merely
informational provenance. A change affecting selectors, ordering,
normalization, randomness, coverage, or natural-ID assignment must update it.
Golden plan vectors should make that obligation testable. The package version
is recorded as provenance but should not by itself invalidate every strategy's
cache.

The RNG compatibility identity covers the generator operations used by the
strategy, not just its bit generator. Initially this may need to pin the exact
NumPy version. It can name a broader tested range only when golden vectors prove
that the relevant operations are stable, or be replaced by a Flower-owned
versioned RNG contract. ``PCG64``'s stable integer stream alone does not make
NumPy ``Generator`` distribution and shuffle methods version-stable.

Cache identity
~~~~~~~~~~~~~~

The future cache key should derive from explicit validated inputs:

.. code-block:: text

   hash(
       canonicalization version,
       recipe schema and effective recipe,
       prepared dataset identity and ordered schema,
       preprocessing and row-order identity,
       strategy provider and stable type ID,
       algorithm version,
       plan format version,
       RNG provider, compatibility identity, bit generator, and concrete seed
   )

Hugging Face Datasets demonstrates the value of transform fingerprints and
cached index mappings, but its fingerprint is adapter evidence, not sufficient
universal identity. If a backend or callable cannot provide a trustworthy
identity, the result is explicitly non-cacheable or requires a caller-supplied
versioned identity.

Artifact publication should write uniquely named content-addressed blobs,
validate and checksum them, and atomically replace only the manifest or pointer
after every blob is durable. A blob referenced by an older manifest must never
be overwritten. Relative references are resolved from the manifest location;
absolute paths and ``..`` traversal are rejected unless a separate explicit URI
policy allows them.

Cache lookup and explicit replay have different failure policies. Opportunistic
lookup may report an invalid artifact as a miss and recompute. Loading a named
plan for exact replay must raise a precise missing, checksum, compatibility, or
validation error and must never fall back to recomputation.

Checksums detect corruption but do not authenticate an attacker who can replace
both manifest and blobs; artifact signatures are outside this proposal's scope.
A retained plan can be logged to MLflow or another research system, but the core
artifact remains self-describing.

Observability
~~~~~~~~~~~~~

Future planning and cache code should use the package logger:

* ``DEBUG`` for planning decisions, cache lookup, hit, miss, and invalidation;
* ``INFO`` only for meaningful user-visible lifecycle milestones;
* warnings or exceptions for degraded reproducibility and invalid artifacts;
* no ``print`` calls and no credentials or full sensitive configuration in
  logs.

Logging is observability, not part of the recipe or cache identity.

Recommendation and implications
-------------------------------

Adopt Direction C as the target, with the ergonomic session from Direction B
only as a convenience facade.

This recommendation intentionally permits replacing the current base contract.
It does not require a flag day:

* Existing built-in partitioner class names can initially act as recipe
  facades.
* A separate compatibility wrapper can support the current dataset setter and
  ``load_partition`` for implementations that expose the new planning
  protocol. It must not make the immutable recipe itself stateful.
* Legacy or custom executors that do not expose a plan remain opaque runtime
  implementations: they are non-portable and non-cacheable rather than being
  adapted by inspecting private state.
* New APIs should not expose mutable dataset assignment.
* Public mutable mapping views and the mutable FDS partitioner registry also
  need an explicit compatibility decision. Read-only views, copies, or named
  mutation operations should replace implicit mutation only through a tested
  deprecation path.
* Final removal of the setter, mutable views, or change in subclass
  requirements belongs in a major-version deprecation process.

The main cost is up-front contract design. That cost is justified because both
configuration and caching otherwise replicate the current temporal state
machine in a persistent format. Solving the boundary first localizes future
work: each partitioning algorithm implements recipe validation and plan
creation, while shared modules own encoding, plan validation, persistence,
cache lookup, and backend materialization.

Proposed review sequence after this decision
--------------------------------------------

Each item should be a separately reviewable pull request or small stack. Do not
combine migration of every partitioner with configuration and caching.

#. Specify the recipe, prepared-input, row-plan, and column-plan protocols in
   executable contract tests. Prototype one simple horizontal, one
   data-dependent horizontal, and one vertical strategy.
#. Decide the minimal public API after evaluating direct-use ergonomics and the
   optional runtime view. Keep implementation helpers private.
#. Migrate built-in partitioners in small behavioral groups. Preserve input
   coordinate identity, reset RNGs per plan, and separate requested from exact
   partition counts.
#. Update FDS orchestration and metrics to consume ready plans/views. Remove
   side effects from inspection APIs and add a compatibility/deprecation layer
   covering the dataset setter, mutable mapping accessors, and FDS registry
   mutation.
#. Add the strict recipe registry and in-memory codecs. Test every built-in and
   at least one third-party provider before adding file syntax.
#. Add human and machine file formats, schema migrations, safe-loading tests,
   and FDS recipe support.
#. Design and add plan persistence, validation, atomic publication, and cache
   policy as a separate feature.
#. Add backend adapters only after plan semantics no longer depend on Hugging
   Face object behavior.

Questions to resolve in the prototype
-------------------------------------

The architecture recommendation resolves the main boundaries, but these details
need evidence from a small prototype:

* Should the existing ``Partitioner`` name become the immutable recipe, or
  should a new recipe type sit beside a deprecated executor?
* Is ``recipe.plan(dataset)`` sufficient for standalone users, or is
  ``recipe.partition(dataset) -> PartitionedDataset`` worth making public?
* What is the minimum stable dataset-descriptor protocol, and how does it
  report identity strength without promising a full content hash?
* Which coverage, overlap, duplicate, empty-partition, and ordering invariants
  are common, and which must be declared per strategy?
* Should direct column names be the only first implementation, or is there
  enough cross-component evidence to introduce explicit user-defined schema
  roles immediately?
* Can a small explicit validated codec meet the requirements, or does generated
  JSON Schema justify a validation dependency?
* Which selector representation is small enough for common plans and scalable
  enough for large datasets?

These are prototype questions, not reasons to keep mutable binding. They should
be answered before a public configuration schema freezes their consequences.

Acceptance criteria for the redesign
------------------------------------

The redesign is ready for configuration work when:

* recipe inspection and cloning require no dataset;
* repeated planning from the same seeded recipe and prepared input is
  independent of prior method calls;
* every built-in yields a validated tagged plan without exposing live mutable
  internals;
* row and column plans retain documented ordering and input-coordinate
  semantics;
* exact plan partition counts are available without ambiguous recipe
  properties;
* FDS can load partitions without mutating recipe objects;
* metrics need no dummy partition load or direct dataset binding;
* a third-party strategy can implement the public protocol without copying
  private flags;
* opaque legacy executors are clearly non-portable and non-cacheable;
* every public mutable/introspection behavior has an explicit, tested
  compatibility and deprecation decision.

The configuration layer is ready for file I/O when:

* every built-in recipe using only portable or registered values round-trips
  through pure data;
* a generic ``IdToSizeFncPartitioner`` with an unregistered callable is
  explicitly runtime-only and fails export precisely;
* unknown versions, types, and fields fail clearly;
* defaults are materialized and canonical hashes are stable;
* pure decoding and validation cannot import file-selected code, and plugin
  instantiation requires an explicit allowlist and trusted-code step;
* non-portable callables and sources fail export precisely;
* schema migrations are pure and tested independently of datasets.

The plan cache is ready when:

* artifacts validate against the effective recipe and the prepared input at
  the descriptor's declared identity strength;
* row/column selectors, bounds, checksums, and strategy policies are validated;
* selector-affecting behavior changes require a strategy compatibility-version
  update and are detected by golden plan vectors;
* immutable blob and manifest publication is atomic and concurrency-safe;
* manifest-relative references resolve identically in every loader and
  relocation is tested;
* corrupt, incomplete, moved, or mismatched artifacts have deterministic
  behavior: opportunistic lookup misses, while explicit replay fails without
  recomputation;
* public tests prove reuse through behavior rather than private readiness
  flags.

Primary references
------------------

The following current primary sources informed the recommendation:

* `Developing scikit-learn estimators
  <https://scikit-learn.org/stable/developers/develop.html>`_: constructor
  parameters, public introspection, cloning, and separation from data-dependent
  state.
* `Scikit-learn model persistence
  <https://scikit-learn.org/stable/model_persistence.html>`_: environment
  coupling and arbitrary-code-execution risks of pickle-based persistence.
* `Scikit-learn KFold
  <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html>`_:
  a configured splitter consumes data in an explicit ``split`` operation and
  returns indices.
* `Hugging Face Datasets cache
  <https://huggingface.co/docs/datasets/main/en/about_cache>`_: transformed
  dataset fingerprints and cache invalidation.
* `Hugging Face Dataset API
  <https://huggingface.co/docs/datasets/main/package_reference/main_classes>`_:
  row-index mappings, column selection, and selection cache behavior.
* `Hydra object instantiation
  <https://hydra.cc/docs/advanced/instantiate_objects/overview/>`_ and its
  `target whitelist security guidance
  <https://hydra.cc/docs/upgrades/1.3_to_1.4/instantiate_target_whitelist/>`_:
  import-path construction and its execution boundary.
* `Pydantic discriminated unions
  <https://docs.pydantic.dev/latest/concepts/unions/#discriminated-unions>`_
  and `JSON Schema generation
  <https://docs.pydantic.dev/latest/concepts/json_schema/>`_: tagged validation
  and machine-readable schemas.
* `Pydantic model configuration
  <https://docs.pydantic.dev/latest/api/config/>`_: strict validation and
  unknown-field handling are explicit choices.
* `Python dataclasses
  <https://docs.python.org/3/library/dataclasses.html>`_: value-style Python
  models and the limits of emulated immutability.
* `Python packaging plugin discovery
  <https://packaging.python.org/en/latest/guides/creating-and-discovering-plugins/>`_:
  entry points as an installed extension registry.
* `Python importlib.metadata entry points
  <https://docs.python.org/3/library/importlib.metadata.html#entry-points>`_:
  discovery is separate from loading installed plugin code.
* `NumPy random Generator
  <https://numpy.org/doc/stable/reference/random/generator.html>`_ and its
  `compatibility policy
  <https://numpy.org/doc/stable/reference/random/compatibility.html>`_: seed,
  bit-generator, and stream-compatibility limits.
* `Apache Arrow IPC
  <https://arrow.apache.org/docs/python/ipc.html>`_: a portable candidate for
  large typed selector artifacts.
* `RFC 8785
  <https://www.rfc-editor.org/rfc/rfc8785.html>`_: deterministic JSON
  canonicalization.
* `MLflow dataset tracking <https://mlflow.org/docs/latest/dataset/>`_:
  dataset source, digest, schema, and artifact provenance.
* `Python os.replace <https://docs.python.org/3/library/os.html#os.replace>`_:
  atomic same-filesystem replacement for future artifact publication.
