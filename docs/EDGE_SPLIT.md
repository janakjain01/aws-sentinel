# Running the checks on the station itself

**Status: design, not implementation.** Nothing in this document has been built or
tested on hardware. It exists because the problem statement lists "Edge AI for low-power
deployment on ESP32" as a suggested technology, and the honest answer to "why haven't
you?" is more useful than silence.

---

## Why it is not built

Two reasons, in order of how much they matter.

**We have no ESP32 and no sensors.** Anything written without running it on the board
would be an untested claim, and this project's whole argument is that every number in it
was measured. A flash-size estimate produced by reasoning rather than by flashing a chip
is exactly the kind of claim we have refused to make elsewhere.

**Half our detection is structurally central.** The neighbour comparison — the test that
separates a heatwave from a broken sensor — needs the *other stations'* readings at the
same hour. A chip sitting on a pole cannot see its neighbours. So "put the model on the
ESP32" is not a port; it is a decision about which half goes where.

---

## Which checks could run on the station

Read off what each test actually needs, not off what would be convenient.

| Check | Needs | On the station? | State it would carry |
|---|---|---|---|
| Range | a constant | **yes** | none |
| Dew point ≤ air temperature | the reading itself | **yes** | none |
| No data | the absence of a reading | **yes** | none |
| Stuck / flatline | the last 6 readings | **yes** | 6 floats × 3 parameters |
| Implausible step | the previous reading, plus a scale | **yes** | 1 float + a running median |
| Noise burst | a 12-hour window, plus this station's own scatter | **yes, with care** | 12 floats × 3 + a running median |
| Own climatology | a median per month and hour, for this station | **partly** | a 12 × 24 table per parameter — about 3.5 kB as int16 |
| Neighbour disagreement | other stations, same hour | **no** | — |
| Calibration drift | 30 days of neighbour deviation | **no** | — |
| Severity model | 19 residual features, six of them neighbour-derived | **no** | — |

Five of the nine rule families need nothing but the station's own recent readings. Those
are the ones that would go on the chip. Two more are borderline. The last three are
central by construction.

## What that split would buy

The five local checks are exactly the ones that catch a **dead, stuck or physically
impossible** reading — and those are the failures where sending the data at all is the
mistake. A station that detects its own stuck sensor can stop transmitting a value it
knows is wrong, and flag itself instead. That is worth having even when the link is down,
which is precisely when a central system is blind.

What stays central is the subtler half: drift, spatial disagreement, and severity
ranking. Those are also the checks that benefit from seeing the whole network, so
centralising them is not a compromise — it is where they belong.

## What it would cost to find out

Honestly stated, because this is the part usually hand-waved:

1. Buy one ESP32 and a BME280 (temperature, pressure, humidity in one part).
2. Port the five local rules. They are arithmetic on a ring buffer — no model, no
   library, no floating-point surprises beyond what the part already does.
3. Measure three things that cannot be predicted from a laptop: flash used, RAM used at
   peak, and current drawn per screening pass.
4. Only then write down whether it fits.

Steps 1 to 3 are perhaps a weekend. Step 4 is the only one that produces a claim we would
be willing to put on a slide.

## What we will not claim

- That the severity model fits on an ESP32. We have not tried to quantise it and have no
  measurement either way.
- That the system works offline today. It does not; screening is central.
- A power figure, a flash figure, or a latency figure for the chip. We have measured
  those on a CPU and only on a CPU.
