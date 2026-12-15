# JRunGTAP

A Julia reimplementation of the **GEMPACK/RunGTAP** workflow for the standard **GTAP CGE model**, supporting both **version 6.2** (the traditional model) and **version 7** (Corong et al. 2017).

The models are described in:
- Hertel & Tsigas (1997), "Structure of the Standard GTAP Model", Ch. 2 in Hertel (ed.) *Global Trade Analysis*, Cambridge University Press. *(v6.2)*
- McDougall (2003), "A New Regional Household Demand System for GTAP", GTAP Technical Paper No. 20. *(CDE demand system, both versions)*
- Corong, E., Hertel, T., McDougall, R., Tsigas, M. & van der Mensbrugghe, D. (2017), "The Standard GTAP Model, Version 7", *Journal of Global Economic Analysis* 2(1): 1–119. *(v7)*

---

## Features

- Supports **GTAP model v6.2 and v7** — select via `model = v62` or `model = v7` in the config file.
- Reads data directly from a **GTAPAgg3** zip archive (`.har` files).
- Four solution methods:
  - **Johansen** — single linearisation step (fast; accurate for small shocks).
  - **Euler** — multi-step, rebuilds the Jacobian at each sub-step (1st-order accuracy).
  - **Gragg** — modified midpoint method (2nd-order accuracy; ~2× the cost of Euler).
  - **Gragg + Richardson extrapolation** — automatic when `steps` is a multiple of 3 and ≥ 6; runs three Gragg passes at [n, 2n, 3n] steps and extrapolates h²→0 (polynomial order 2, substantially higher effective accuracy).
- **LU factorization reuse** — in Euler and Gragg, the Jacobian is factorized once at the first sub-step and reused as a preconditioner for all subsequent steps via one round of iterative refinement. The Jacobian is still rebuilt analytically at each step; only the factorization is amortized. For a Gragg/6 run with Richardson extrapolation (3 passes × 6 steps × 2 solves each = 36 solves), this reduces LU factorizations from 36 to 3.
- Flexible **closure** via variable swaps in the experiment config file — supports all standard closures from Burfisher (2021) Table ME 3.4.
- Exports results to **CSV** — all endogenous variables plus derived reporting aggregates (GDP, trade value indices, terms of trade, factor price ratios, equivalent variation, etc.) for both v6.2 and v7, matching the RunGTAP Results tab output.
- On-screen summary with a **regional welfare table** (utility, income, CPI, equivalent variation in million USD), swapped-in variable values, and validation checks (Walras' law, income–expenditure balance, factor market clearing). Multi-dimensional variables (quantities, prices, trade flows) are not printed — use `get_result` / `get_result_v7` or the CSV export for those.

### GTAP v7 structural additions
Version 7 introduces several key model extensions relative to v6.2:
- **Activities separate from commodities**: production activities (ACTS) are distinct from traded commodities (COMM), linked by a CET/CES *make matrix* (MAKES/MAKEB).
- **Three endowment types**: mobile, sluggish, and fixed endowments, controlled by the ENDOWFLAG matrix.
- **Additional nesting**: composite intermediates with ESUBC (substitution among intermediates) and ESUBT (VA vs. intermediates).
- **Activity-specific taxes**: output (`to`), endowment income (`tinc`), and firm-demand (`tfe`) taxes.
- **Government CES demand**: substitution among government expenditure items with elasticity ESUBG(r).
- **Technology decomposition**: `afe`, `ao`, `ava`, `af`, and `aint` are *endogenous* in v7 — each is defined by an equation that sums component shifters (sector, region, all). The exogenous component to shock is the `*all` variant. JRunGTAP handles this transparently: writing `shock afe[Capital, ACTS, Taiwan] = -5.0` in a `.cfg` file automatically applies the shock to `afeall` (see [Technology shocks (v7)](#technology-shocks-v7) below).

---

## Repository contents

| Path | Description |
|---|---|
| `Project.toml` | Julia package manifest (`JRunGTAP v0.1.0`; only external dep: PyCall) |
| `RunGTAP.jl` / `jrungtap.jl` | Backward-compat shims — activate the package env and re-export via `using JRunGTAP` |
| `templates/template.cfg` | Template experiment config file with documentation |
| `templates/variables.txt` | Reference list of all endogenous and exogenous variables (v6.2) |
| **`src/`** | |
| `src/JRunGTAP.jl` | Module entry point — includes all sub-files, declares exports |
| `src/RunGTAP_core.jl` | Solver, runners, result accessors, interactive runner |
| **v6.2 model** | |
| `src/gtap_v62.jl` | Sets, data structs, derived coefficients, equation residuals (v6.2) |
| `src/gtap_pack.jl` | Pack/unpack the endogenous variable vector; `F_core` residual function |
| `src/gtap_analytical.jl` | Analytical sparse Jacobian builder (`build_A_analytical`) |
| `src/gtap_euler.jl` | Level-update for multi-step Euler/Gragg integration (v6.2) |
| `src/load_gtapAgg3.jl` | HAR file loader for GTAPAgg3 v6.2 zip archives |
| **v7 model** | |
| `src/gtap_v7.jl` | Sets, data structs, derived coefficients, equation residuals (v7) |
| `src/gtap_pack_v7.jl` | Pack/unpack for v7; `F_core_v7` residual function |
| `src/gtap_analytical_v7.jl` | Cached sparsity-pattern + compressed finite-difference Jacobian builder (v7) |
| `src/gtap_jacobian_analytical_v7.jl` | Direct analytical Jacobian builder for v7 (< 1 s; used by default) |
| `src/gtap_euler_v7.jl` | Level-update for multi-step integration (v7) |
| `src/load_gtapAgg3_v7.jl` | HAR file loader for GTAPv7 zip archives |
| **Shared** | |
| `src/gtap_solver.jl` | Solution accessor (`get_variable`) |
| `src/gtap_names.jl` | Name-to-index resolution; config parser (shared) |
| `src/gtap_names_v7.jl` | v7-specific overloads for name resolution |
| `src/har_reader.py` | Pure-Python HAR reader (called via PyCall) |

---

## Requirements

### Installing JRunGTAP

JRunGTAP is distributed via a custom Julia registry. Add the registry once per machine, then install as usual:

```julia
using Pkg
Pkg.Registry.add(url = "https://github.com/robertoroson/JRunGTAPRegistry.git")
Pkg.add("JRunGTAP")
```

The registry step is a one-time setup. After that, `Pkg.update()` will also pick up future JRunGTAP releases automatically.

If you prefer to install directly from GitHub without adding the registry:

```julia
Pkg.add(url = "https://github.com/robertoroson/JRunGTAP.git")
```

Or, if you have cloned the repository and want to develop it locally:

```julia
Pkg.develop(path = "/path/to/JRunGTAP")
```

The only external dependency is `PyCall`; all other dependencies (`SparseArrays`, `LinearAlgebra`, `Printf`, `Statistics`) are Julia standard-library packages and are installed automatically.

### Python

`PyCall` bridges Julia to a small Python helper (`har_reader.py`) that reads GEMPACK HAR binary files. You need:

- **Python 3** (any recent version) accessible to PyCall.
- The **NumPy** package:

```bash
pip install numpy
```

If PyCall is not yet configured to use your Python installation, set the environment variable before installing:

```julia
ENV["PYTHON"] = "path/to/python"   # e.g. "C:/Users/you/AppData/Local/Programs/Python/Python313/python.exe"
Pkg.build("PyCall")
```

### Data

JRunGTAP reads data from a **GTAPAgg3** zip archive. This archive is produced by the GTAPAgg3 aggregation software and must contain:

- `sets.har` — set definitions
- `basedata.har` — benchmark flow data
- `default.prm` — elasticity parameters

GTAP data are proprietary and distributed separately by the [GTAP Center](https://www.gtap.agecon.purdue.edu/).

---

## Quick start

```julia
using JRunGTAP
run_gtap_interactive()
```

The interactive runner will prompt you for:
1. The path to your GTAPAgg3 zip file.
2. The name of an experiment (reads `<name>.cfg`, writes `<name>.csv`).

> **Backward compatibility:** `include("RunGTAP.jl")` and `include("jrungtap.jl")` still work as before — they activate the package environment and load `JRunGTAP` for you.

---

## Experiment config file

Each experiment is described by a plain-text `.cfg` file. Copy and edit `template.cfg`:

```
# Method and accuracy
method = euler        # johansen | euler | gragg
steps  = 10           # number of sub-steps (euler and gragg only)

# Shocks: variable[index1, index2, ...] = percentage-point change
shock  tm[rice, Japan] = 50.0       # 50 pp tariff on rice imports into Japan

# Closure swaps (optional): endogenous <-> exogenous
# swap   rental[Japan] <-> qo_endw[Capital, Japan]   # long-run capital

# User-defined sets (optional)
# set agri = [rice, wheat, grains]
```

Variable names, index conventions, and available closure swaps are documented in `variables.txt` and in the sections below.

---

## Technology shocks (v7)

In GTAP v7 the technology variables `afe`, `ao`, `ava`, `af`, and `aint` are **endogenous**: each is defined by a decomposition equation that sums component shifters:

| User-friendly name | v7 equation | Exogenous component to shock |
|---|---|---|
| `afe[e, a, r]` | `afecom[e] + afesec[a] + afereg[r] + afeall[e,a,r]` | `afeall` |
| `ao[a, r]` | `aosec[a] + aoreg[r] + aoall[a,r]` | `aoall` |
| `ava[a, r]` | `avasec[a] + avareg[r] + avaall[a,r]` | `avaall` |
| `af[c, a, r]` | `afcom[c] + afsec[a] + afreg[r] + afall[c,a,r]` | `afall` |
| `aint[a, r]` | `aintsec[a] + aintreg[r] + aintall[a,r]` | `aintall` |

**You do not need to know this.** JRunGTAP transparently maps the user-friendly name to the correct exogenous field. Write shocks and swaps using the short name:

```
shock  afe[Capital, ACTS, Taiwan]    = -5.0   # 5% capital productivity decline in all Taiwan sectors
shock  ao[Computer, Taiwan]          = -3.0   # 3% output tech decline in Taiwan Computer sector
shock  ava[Computer, Taiwan]         =  2.0   # 2% value-added tech gain
shock  aint[MacchIndus, Germania]    = -1.0   # 1% intermediate-input efficiency loss
```

The same transparent mapping applies to the **exog_in side of closure swaps** — you can write `ao`, `ava`, `afe`, `aint` directly:

```
swap  qo[Computer, Taiwan]    <-> ao[Computer, Taiwan]     # fix output, endogenise output tech
swap  qva[Computer, Taiwan]   <-> ava[Computer, Taiwan]    # fix VA quantity, endogenise VA tech
swap  qfe[Capital, Agr, Taiwan] <-> afe[Capital, Agr, Taiwan]  # fix factor demand, endogenise factor tech
swap  qint[Computer, Taiwan]  <-> aint[Computer, Taiwan]   # fix intermediates, endogenise bundle tech
```

> **Note on `af` (v7 only)**: although `af` works as a shock, it is **not supported as a swap instrument in v7**. `af` maps to `afall[c,a,r]`, which is only one additive component of the composite `afa` shifter. Because the solver can fix `qfa` by adjusting the other `afa` components, `afall` remains unconstrained and the swap has no effect. In **v6.2**, `af` is directly exogenous and works fine as a swap instrument: `swap qf[c,j,r] <-> af[c,j,r]`.

The set `ACTS` expands to all activities. Named elements, model sets, and user-defined sets all work as in any other shock or swap.

> **Background**: in v6.2 these variables were exogenous and could be shocked and swapped directly. In v7 the decomposition allows independent control of sector-neutral, region-neutral, and fully-specific tech change; only the `*all` component (the fully-specific shifter) is exogenous in the standard closure.

---

## Closure swaps (v7)

The standard closure is GTAP's default. Any endogenous variable can be fixed (moved to exogenous) by swapping it with an exogenous variable of the same dimension. The syntax in a `.cfg` file is:

```
swap <endo_var>[indices] <-> <exo_var>[indices]
swap <endo_var>[indices] <-> <exo_var>[indices] fix_at = <value>   # optional, default 0.0
```

The table below lists the most common closure swaps, following **Burfisher (2021) Table ME 3.4** (*Introduction to Computable General Equilibrium Models*, Cambridge University Press), with the v7 variable names used in JRunGTAP:

| Closure | Effect | Swap (v7) | Burfisher v6.22 equivalent |
|---|---|---|---|
| **Factor unemployment** | Fixes the nominal factor return; lets factor supply adjust | `pe[f, r] <-> qe[f, r]` | `qo(f,r) = pfactreal(f,r)` |
| **Export quantity control** | Fixes bilateral export volume; endogenises export tax | `qxs[c, r, s] <-> txs[c, r, s]` | `qxs(i,r,s) = txs(i,r,s)` |
| **Import quantity control** | Fixes bilateral import volume; endogenises bilateral tariff | `qxs[c, s, r] <-> tms[c, s, r]` | `qiw(i,s) = tm(i,s)` |
| **Insulate domestic production** | Fixes activity output; endogenises export subsidy | `qo[c, r] <-> tx[c, r]` | `qo(i,s) = tx(i,s)` |
| **Variable import levy** | Fixes domestic/world price ratio; endogenises aggregate import tariff | `pr[c, r] <-> tm[c, r]` | `pr(i,r) = tm(i,r)` |
| **Balanced government budget** | Fixes indirect tax revenue share; endogenises private consumption tax | `del_indtaxr[r] <-> tpreg[r]` | `tp(r) = del_ttaxr(r)` |
| **Government consumption change** | Fixes government utility; lets government demand shift absorb the change | `ug[r] <-> dpgov[r]` | `dpgov(r) = ug(r)` |
| **Fixed savings price** | Fixes regional savings price; lets savings demand shift adjust | `psave[r] <-> dpsave[r]` | `dpsave(r) = DTBALR(r)` |
| **Export volume targeting** | Fixes aggregate FOB export volume index; endogenises export tax | `qxw[c, r] <-> tx[c, r]` | `qxw(i,r) = tx(i,r)` |
| **Export price targeting** | Fixes aggregate FOB export price index; endogenises export tax | `pxw[c, r] <-> tx[c, r]` | `pxw(i,r) = tx(i,r)` |
| **Fix output, endogenise tech** | Fixes activity output at zero change; lets output-augmenting tech adjust | `qo[a, r] <-> ao[a, r]` | — |
| **Fix value-added, endogenise VA tech** | Fixes value-added quantity at zero change; lets VA tech adjust | `qva[a, r] <-> ava[a, r]` | — |
| **Fix intermediate input, endogenise tech** | Fixes total intermediate input demand; lets intermediate-bundle tech adjust | `qint[a, r] <-> aint[a, r]` | — |
| **Fix factor demand, endogenise factor tech** | Fixes a specific factor–activity demand; lets factor-augmenting tech adjust | `qfe[e, a, r] <-> afe[e, a, r]` | — |

Multiple swaps can be combined in a single experiment. For example, the unemployment closure for EU regions alongside standard tariff shocks:

```
model  = v7
method = gragg
steps  = 3

shock  tms[Electricity, Taiwan, Italia]  = 10.0
shock  tms[Electricity, China,  Italia]  =  5.0
# ... further shocks ...

swap   pe[UnSkLab, Italia]  <-> qe[UnSkLab, Italia]
swap   pe[UnSkLab, Francia] <-> qe[UnSkLab, Francia]
```

> **Note on v7 naming**: the aggregate private consumption tax is `tpreg` in v7 (as opposed to `tp` in v6.22). All other variable names in the table follow the v7 convention from Corong et al. (2017).

---

## Programmatic use — v7

```julia
using JRunGTAP

# Load GTAPv7 data
s7, d7, C7 = load_data_v7("mydata_v7.zip")

# Build a simple tariff experiment
exp = gtap_experiment("tariff_v7"; shocks = Dict("tm[1,1]" => 10.0), method = :euler, steps = 10)
sol7 = run_gtap_v7(exp, "mydata_v7.zip")

# Extract results
pds = get_result_v7(sol7, :pds)   # domestic commodity prices (nC × nR)
qo  = get_result_v7(sol7, :qo)    # activity output (nA × nR)
```

Or via config file with `model = v7`:
```
model  = v7
method = euler
steps  = 10
shock  tm[1,1] = 10.0
```

## Programmatic use — v6.2

```julia
using JRunGTAP

# Load data
s, d, C = load_data("mydata.zip")

# Parse a config file
method, steps, raw_shocks, raw_swaps, user_sets = parse_config("myexp.cfg")
shocks, swaps = resolve_config(raw_shocks, raw_swaps, user_sets, s)

# Run
exp = gtap_experiment("mydata.zip"; shocks=shocks, swaps=swaps, method=method, steps=steps)
sol = run_gtap(exp)

# Inspect and export
show_results(sol)
export_results(sol, "myexp.csv")
```

---

## Solution methods

| Method | Config keyword | `steps` | Accuracy | Jacobian builds |
|---|---|---|---|---|
| Johansen | `johansen` | — | O(shock) | 1 (total) |
| Euler | `euler` | N | O(1/N) | N |
| Gragg (modified midpoint) | `gragg` | N | O(1/N²) | 2N |
| Gragg + Richardson | `gragg` | 6, 9, 12, … | O(1/N⁴)+ | 2(n+2n+3n)=12n |

**Richardson extrapolation** is activated automatically when `steps` is a multiple of 3 and ≥ 6. The solver runs three Gragg passes at n, 2n, and 3n sub-steps (where n = steps/3) and combines them via barycentric Lagrange interpolation in 1/n² to eliminate the leading O(h²) error term. With `steps = 6` (passes at 2, 4, 6 steps) the result is generally more accurate than plain Gragg with `steps = 12`.

For small shocks (< 5 pp), Johansen is adequate. For large shocks, `gragg` with `steps = 6` or `steps = 9` (Richardson) is recommended.

### v7 Jacobian: direct analytical builder

The default Jacobian builder (`gtap_jacobian_analytical_v7.jl`) constructs the GTAPv7 system matrix analytically by reading each coefficient directly from the data. Build time is under 1 second for any dataset size. The result is cached to disk next to the data zip and reused on subsequent runs.

`gtap_analytical_v7.jl` provides an alternative builder that caches the sparsity pattern on the first call and subsequently uses **greedy column colouring** with compressed finite differences. Columns that share no common row are probed simultaneously in a single residual evaluation. Because the model is exactly linear in percentage changes, compressed FD is numerically exact. Typical GTAP datasets reach 20–50 colour groups, giving a 2000–5000× speedup over column-by-column probing for subsequent Euler/Gragg sub-steps.

---

## Validation against RunGTAP

JRunGTAP results have been compared against **RunGTAP 3.75** (GEMPACK) on a standard swap experiment:

**Experiment TwC1** — `qxw[Computer, Taiwan] <-> ao[Computer, Taiwan]`, `fix_at = -5.0`  
Dataset: `GTAP12_15x15x17.zip` (15 sectors × 17 regions, matching RunGTAP's aggregation)

| Variable | JRunGTAP Gragg/6 | RunGTAP (GEMPACK) | Difference |
|---|---|---|---|
| `qxw[Computer, Taiwan]` | −5.00 | −5.00 | 0.00 (swap target, exact) |
| `qo[Computer, Taiwan]` | −4.74 | −4.84 | ~2% relative |

The ~2% gap in `qo` is the expected **linearisation error** from 6-step Gragg integration. Cross-sector spillovers (all other Taiwan sectors positive, rest-of-world small negative) are qualitatively and quantitatively consistent with RunGTAP.

---

## On-screen summary

After each run, `show_results` prints:

1. **Regional welfare table** — one row per region, plus a WORLD total:
   - `welfare(u)` — percentage change in utility.
   - `income(y)` — percentage change in regional household income.
   - `CPI(p)` — percentage change in the consumer price index.
   - `EV (mn USD)` — equivalent variation in million USD, computed as `EV[r] = INCOME[r] × u[r] / 100` (exact for Johansen; a good approximation for Euler/Gragg).
2. **Swapped-in variables** — the endogenous value of any variable moved to endogenous by a closure swap.
3. **Validation checks** — Walras' law, income–expenditure balance, factor market clearing.

Multi-dimensional results (quantities, prices, trade flows) are not printed on screen — use `get_result` / `get_result_v7` or the CSV export to inspect them.

---

## CSV output

`export_results(sol, "name.csv")` writes a file with columns:

```
experiment, variable, dim1, dim2, dim3, dim4, pct_change
```

All values are percentage changes (the linearised model's native unit). Non-zero entries only are written by default (`skip_zeros=true`). The file covers three classes of variables:

### 1. Endogenous solution variables

All variables solved as part of the GTAP system.

**v7 key groups (~80 variables):**

| Group | Variables |
|---|---|
| Firm quantities | `qo`, `qva`, `qint`, `qfa`, `qfe`, `qfd`, `qfm`, `qca` |
| Firm prices | `po`, `pva`, `pint`, `pfa`, `pfe`, `pfd`, `pfm`, `pca`, `pb`, `ps` |
| Commodity supply | `qc`, `pds`, `qds` |
| Income & welfare | `y`, `yp`, `yg`, `u`, `up`, `ug`, `p`, `ppriv`, `pgov` |
| Final demand — private | `qpa`, `qpd`, `qpm`, `ppa`, `ppd`, `ppm` |
| Final demand — government | `qga`, `qgd`, `qgm`, `pga`, `pgd`, `pgm` |
| Final demand — investment | `qia`, `qid`, `qim`, `pia`, `pid`, `pim`, `qinv`, `pinv`, `qsave`, `psave` |
| Trade | `qxs`, `qms`, `pms`, `pfob`, `pcif`, `pmds`, `pr`, `qst`, `pt` |
| Endowments | `pe`, `pes`, `peb`, `qes`, `rental` |
| Capital dynamics | `ke`, `kb`, `rorc`, `rore` |
| Technology | `ao`, `ava`, `afa`, `afe`, `aint` |
| Tax instruments (effective) | `tpd`, `tpm` |

**v6.2 key groups:** same trade, welfare, and firm modules with v6.2 variable names (`qp`, `qg`, `qcgds`/`pcgds` for investment, `pfe`/`qfe` for factor demands, `pmes_slug`/`qoes_slug` for sluggish endowments).

### 2. Derived reporting aggregates (37 variables, both versions)

Computed post-solution by `gtap_derived_v7` / `gtap_derived_v62`, matching the RunGTAP Results tab. The same set of variables is available for both model versions; dimension names follow the model's own sets (COMM/REG for v7, TRAD_COMM/REG for v6.2).

> **Note on `pxw` and `qxw`**: these two variables are **proper endogenous variables** (not just post-solution aggregates). They are defined by equations in the Jacobian system and can be swapped in closure experiments, matching the original RunGTAP behaviour. All other derived aggregates below are still computed post-solution.

| Group | Variables | Dimensions | Description |
|---|---|---|---|
| Export price & volume | `pxw`, `qxw`, `vxwfob` | COMM × REG | Commodity export price, volume, FOB value (% ch.) — `pxw`/`qxw` are endogenous and swappable |
| Regional export aggregates | `pxwreg`, `qxwreg`, `vxwreg` | REG | Regional export price, volume, value |
| World export aggregates | `pxwcom`, `qxwcom`, `vxwcom` | COMM | World export price, volume, value by commodity |
| Import price & volume | `pmw`, `qmw`, `vmwcif` | COMM × REG | Commodity import price, volume, CIF value (% ch.) |
| Regional import aggregates | `pmwreg`, `qmwreg`, `vmwreg` | REG | Regional import price, volume, value |
| World import aggregates | `pmwcom`, `qmwcom`, `vmwcom` | COMM | World import price, volume, value by commodity |
| World commodity | `pw`, `qow`, `valuew` | COMM | World price, supply quantity, supply value |
| Trade balance | `del_tbal`, `del_tbalc`, `del_tbalry` | REG / COMM×REG / REG | Dollar change in X−M; by commodity; as % of world income |
| Terms of trade | `psw`, `pdw`, `tot` | REG | Export price index, import price index, terms of trade |
| GDP | `vgdp`, `pgdp`, `qgdp` | REG | Nominal GDP, deflator (CPI), real GDP |
| Factor prices | `pfactreal` | ENDW × ACTS × REG | Factor return relative to CPI (v7: uses `peb`; v6.2: uses `pfe`) |
| Factor prices | `pebfactreal` | ENDWMS × REG | Mobile/sluggish return relative to CPI (v7 only) |
| Value added | `compvalad` | ACTS × REG | Composition of value added (= `qva`) |
| Welfare | `EV` | REG | Equivalent variation, mn USD |
| Welfare | `ueprivev`, `yev` | REG | EV calculation components |

> **Note**: `vgdp`, `vxwfob`, etc. are percentage changes, not dollar amounts. `del_tbal` and `EV` are dollar changes (mn USD). `del_tbalry` is a ratio (%).

### 3. Swapped-in variables

Any variable moved to endogenous by a closure swap is written as `swapped_in` rows, with the variable name in `dim1`.

### Programmatic access to derived aggregates

Derived aggregates are accessible via `get_result` / `get_result_v7` exactly like any endogenous variable:

```julia
# v7
qxw  = get_result_v7(sol7, :qxw)   # (nC × nR) export volume index
tot  = get_result_v7(sol7, :tot)   # (nR,)     terms of trade
EV   = get_result_v7(sol7, :EV)    # (nR,)     equivalent variation, mn USD

# v6.2
qxw  = get_result(sol, :qxw)       # (nT × nR) export volume index
qgdp = get_result(sol, :qgdp)      # (nR,)     real GDP
EV   = get_result(sol, :EV)        # (nR,)     equivalent variation, mn USD
```

Or access the full dict directly:

```julia
derived7  = gtap_derived_v7(sol7)   # Dict{Symbol, Array}  (v7)
derived62 = gtap_derived_v62(sol)   # Dict{Symbol, Array}  (v6.2)
```

---

## Data loading notes

### HAR reader: 14-element arrays

`har_reader.py` reads GEMPACK binary HAR files via PyCall. A subtle bug was fixed: GEMPACK data records whose payload is exactly 56 bytes (14 × float32) produce a total record length of 64 bytes, which coincides with the length of GEMPACK inter-page header records. The old reader skipped all 64-byte records unconditionally. The fix parses the page-structure record to determine `elements_per_page` and skips 64-byte records **only at genuine page boundaries**. Arrays affected in standard GTAP datasets with 14 regions: `VKB`, `VDEP`, `SAVE`, `RFLX`, `RDLT`.

### RORFLEX / RORDELTA

The standard GTAP default is `RORFLEX = 10.0` (rate-of-return flexibility) and `RORDELTA = 1` (ROR equalization). Both are read directly from `default.prm` in the data zip when present; the fallback is 10.0 / 1 respectively.

### VKB, VDEP, SAVE

Capital stock (`VKB`), depreciation (`VDEP`), and net savings (`SAVE`) are read from `basedata.har` when available. Estimated fallbacks are used only when these headers are absent from the data file.

---

## License

This code is released for academic and research use. The underlying GTAP model structure and data are subject to the terms of the [GTAP Data Base license](https://www.gtap.agecon.purdue.edu/databases/default.asp).
