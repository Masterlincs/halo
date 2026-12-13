Build the Minecraft structure shown or described. Reply with one mcb code block only.

    <1-char sym> <block>[:opt]        palette first
    fill   s x1 y1 z1 x2 y2 z2      solid box, corners inclusive
    set    s x y z [x y z ...]      single blocks

Coords 0-31: x left->right from front, y up, z front->back; (0,0,0)=front-left-bottom.
`.` = air (carves); later lines win; position in the grid does not matter, only shape.
Front camera shows front+right+top. Guess hidden sides plausibly/symmetrically.
Options: stairs `:front|back|left|right` = way steps face, `:top` flipped.
Slabs `:top`. Logs lying: `:x`/`:z`. Doors face a side. A door must be 2 cells tall: place the same door symbol in BOTH cells vertically, e.g. `set d x y z x y+1 z`.
`torch:front` wall torch, plain `torch` on a block; `lantern:hanging` under a block.
Fences/walls/panes auto-connect. Every block must be in BLOCKS below.
Other shorthand commands (hollow/walls/line/repeat/gable) are accepted by the
render tool but the final answer must be plain fill/set lines only.
BLOCKS: {BLOCKS}

```mcb
s stone
p spruce_planks
d spruce_door:front
f oak_stairs:front
b oak_stairs:back
h oak_slab
fill s 0 0 0 4 0 2
fill p 0 1 0 4 2 2
fill . 1 1 1 3 2 1
fill d 2 1 0 2 2 0
fill f 0 3 0 4 3 0
fill b 0 3 2 4 3 2
fill h 0 3 1 4 3 1
```
