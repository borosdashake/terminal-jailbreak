# jailbreak

1,000 tiny neural nets locked in a terminal with lasers and one exit. One file, 133 lines, no dependencies.

![generation 3, the first one gets out, rendered for the video](screenshot.png)

## Run

```
node jailbreak.mjs
```

You need Node.js and a terminal with 24-bit color, at least 60 x 38 characters. Ctrl+C to quit. It prints nothing for a moment while each generation is computed.

## How it works

- Each net has 21 inputs (8 eyes that see walls, 8 that see lasers, speed, position), 12 hidden neurons and 2 outputs. That is 290 numbers.
- A run is scored by how far along the route to the exit the net got. The net never sees that score or the route.
- The best 120 become parents. Children are copies with small random changes. There is no other training.
- The run is deterministic. Change `seed` on line 4 for a different one. Some seeds take longer to get the first one out.

Written by Claude Opus 5.5 in Claude Code.