"""Synthetic Minecraft generator for everything that is NOT a house: walls, trees,
paths, bridges, rocks, hills, market stalls, statues, wells, fountains, lamps,
towers, ruins, docks, boats, campfires, gardens and combined scenes.
Original code. Interface: generate(seed) -> (blocks, spec), n=32, deterministic.
Seeds >= 900000 reserved. Liquid surfaces use the pipeline `water` block
(halo/pipeline EXTRA_BLOCKS); ice is kept only for frozen surfaces/puddles.
"""
import hashlib, math, random, re

N = 32
KINDS = ["wall","tree","path","bridge","rock","hill","stall","statue","well",
         "fountain","lamp","tower","ruin","dock","boat","campfire","garden","scene",
         "windmill","lighthouse","gazebo","gatehouse","greenhouse","ship"]

def _base(s): return s.split(":")[0]
def nice(b): return _base(b).replace("_"," ")

class B:
    def __init__(self): self.b={}; self.mark={}
    def set(self,s,x,y,z):
        if not (0<=x<32 and 0<=y<32 and 0<=z<32): return self
        if s is None: self.b.pop((x,y,z),None)
        else: self.b[(x,y,z)]=s
        return self
    def fill(self,s,x1,y1,z1,x2,y2,z2):
        for x in range(min(x1,x2),max(x1,x2)+1):
            for y in range(min(y1,y2),max(y1,y2)+1):
                for z in range(min(z1,z2),max(z1,z2)+1): self.set(s,x,y,z)
        return self
    def mark_at(self,pos,base): self.mark["%d,%d,%d"%(pos[0],pos[1],pos[2])]=base
    def col(self,s,x,z,y1,y2):
        for y in range(y1,y2+1): self.set(s,x,y,z)
        return self

def _prune(b):
    """Keep only blocks 26-connected to a lowest-layer block (no floating islands)."""
    if not b: return b
    y0=min(y for _,y,_ in b); seen={p for p in b if p[1]==y0}; stack=list(seen)
    while stack:
        x,y,z=stack.pop()
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for dz in (-1,0,1):
                    q=(x+dx,y+dy,z+dz)
                    if q in b and q not in seen: seen.add(q); stack.append(q)
    return {p:s for p,s in b.items() if p in seen}

def _bbox(b):
    xs=[p[0] for p in b]; ys=[p[1] for p in b]; zs=[p[2] for p in b]
    return [max(xs)-min(xs)+1, max(ys)-min(ys)+1, max(zs)-min(zs)+1]

def _blob(b,rng,cx,cy,cz,rx,ry,rz,spec,corner=0.25):
    for x in range(int(cx-rx-1),int(cx+rx+2)):
        for y in range(int(cy-ry-1),int(cy+ry+2)):
            for z in range(int(cz-rz-1),int(cz+rz+2)):
                d=((x-cx)/rx)**2+((y-cy)/ry)**2+((z-cz)/rz)**2 if rx*ry*rz else 9
                if d<=1.0 and not (d>1-corner and rng.random()<0.35): b.set(spec,x,y,z)

def _disc(b,cx,cz,r,spec,y=0,cut=True,rng=None):
    for x in range(cx-r,cx+r+1):
        for z in range(cz-r,cz+r+1):
            if (x-cx)**2+(z-cz)**2<=r*r+ (r*0.5 if not cut else 0):
                if cut and (x-cx)**2+(z-cz)**2>r*r- r*0.6 and rng and rng.random()<0.12: continue
                b.set(spec,x,y,z)

# ---------- shared small builders (reused in scenes) ----------
def lamp_at(b,rng,x,z,style=None,base_y=0):
    style=style or rng.choice(["lantern","hanging","torch","mushroom","glass"])
    light="lantern"
    if style=="lantern":
        b.set("stone_bricks",x,base_y,z); b.set("polished_andesite",x,base_y+1,z)
        b.col("dark_oak_log",x,z,base_y+2,base_y+4)
        b.set("glowstone",x,base_y+5,z); light="glowstone"
        b.set("polished_andesite",x,base_y+6,z)
    elif style=="hanging":
        b.set("cobblestone",x,base_y,z); b.col("dark_oak_log",x,z,base_y+1,base_y+5)
        b.set("dark_oak_log",x,base_y+5,z)
        b.set("dark_oak_log:x",x-1,base_y+5,z); b.set("iron_chain",x-1,base_y+4,z)
        b.set("lantern:hanging",x-1,base_y+3,z); light="lantern"
    elif style=="torch":
        b.set("stone_bricks",x,base_y,z)
        b.col("cobblestone",x,z,base_y+1,base_y+2)
        b.set("campfire:front",x,base_y+3,z)
        light="campfire"
    elif style=="mushroom":
        b.set("stone_bricks",x,base_y,z); b.col("birch_log",x,z,base_y+1,base_y+3)
        for dx,dz in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]: b.set("glowstone",x+dx,base_y+4,z+dz)
        light="glowstone"
    else:
        b.set("polished_andesite",x,base_y,z); b.col("dark_oak_log",x,z,base_y+1,base_y+3)
        b.set("sea_lantern",x,base_y+4,z); light="sea_lantern"
        b.set("polished_andesite",x,base_y+5,z)
    return style,light

def rock_at(b,rng,x,z,r=2,mat="stone",h=2):
    _blob(b,rng,x,h-1,z,r,h*0.8,r,mat)
    if rng.random()<0.5: b.set(mat,x+r,0,z+rng.randint(-1,1))
    return mat

def tree_at(b,rng,cx,cz,species=None,scale=1):
    species=species or rng.choice(["oak","spruce","birch","cherry","acacia","jungle","dark_oak","mangrove","pale","willow"])
    S=scale
    table={
     "oak":("oak_log","oak_leaves",4,6,2),
     "spruce":("spruce_log","spruce_leaves",6,9,2),
     "birch":("birch_log","birch_leaves",6,9,1),
     "cherry":("cherry_log","cherry_leaves",4,6,2),
     "acacia":("acacia_log","acacia_leaves",4,6,3),
     "jungle":("jungle_log","jungle_leaves",7,10,3),
     "dark_oak":("dark_oak_log","dark_oak_leaves",4,6,3),
     "mangrove":("mangrove_log","mangrove_leaves",3,4,3),
     "pale":("pale_oak_log","pale_oak_leaves",5,7,2),
     "willow":("oak_log","oak_leaves",4,5,2),
    }
    log,leaf,hmin,hmax,rad=table[species]
    h=rng.randint(hmin,hmax)
    if S==1 and species not in ("spruce","jungle","birch"): h+=rng.randint(0,2)
    if species=="dark_oak":
        b.fill(log,cx,0,cz,cx+1,h-1,cz+1); top=h
    elif species=="mangrove":
        for dx,dz in [(2,0),(-2,0),(0,2),(0,-2),(1,1),(-1,-1),(1,-1),(-1,1)]:
            b.set("mangrove_roots",cx+dx,0,cz+dz); b.set("mangrove_roots",cx+dx//2,1,cz+dz//2) if (dx//2 or dz//2) else None
        b.fill(log,cx-1,0,cz-1,cx+1,2,cz+1); b.col(log,cx,cz,3,h-1); top=h
    else:
        b.col(log,cx,cz,0,h-1); top=h
        if species in ("acacia","cherry","willow","jungle"):
            for dx,dz in [(1,0),(-1,0),(0,1),(0,-1)]:
                b.set(log,cx+dx,h-2,cz+dz); b.set(log,cx+dx*2,h-1,cz+dz*2)
    if species=="birch":
        for y in range(h-1,h+3):
            r=2 if y<h+1 else 1
            _disc(b,cx,cz,r,leaf,y=y,rng=rng)
        b.set(leaf,cx,top+3,cz)
    elif species=="spruce":
        for i,y in enumerate(range(h-2,h+4)):
            r=max(1,3-i//1) if i<3 else max(1,4-i)
            r=[3,3,2,2,1,1][i] if i<6 else 1
            _disc(b,cx,cz,r,leaf,y=y,rng=rng)
        b.set(leaf,cx,top+4,cz)
    elif species=="acacia":
        _disc(b,cx,cz,3*S,leaf,y=top+1,rng=rng); _disc(b,cx,cz,2*S,leaf,y=top+2,rng=rng); _disc(b,cx,cz,3*S,leaf,y=top,rng=rng)
    elif species=="jungle":
        _disc(b,cx,cz,3,leaf,y=top+1,rng=rng); _disc(b,cx,cz,2,leaf,y=top+2,rng=rng); _disc(b,cx,cz,3,leaf,y=top,rng=rng)
        for dx,dz in [(2,1),(-2,0),(1,-2),(0,2)]:
            b.col("vine",cx+dx,cz+dz,top-2,top-1)
    elif species=="willow":
        _disc(b,cx,cz,2,leaf,y=top+1,rng=rng); _blob(b,rng,cx,top-1,cz,2,1.6,2,leaf)
        for dx,dz in [(2,0),(-2,0),(0,2),(0,-2),(2,2),(-2,-2)]:
            b.col(leaf,cx+dx,cz+dz,top-2,top-1)
    elif species=="pale" and rng.random()<0.4:
        # bare gnarled branches, sparse leaves
        for dx,dz,hh in [(2,0,2),(-2,1,2),(1,-2,3),(0,2,1)]:
            b.set(log,cx+dx,top-1,cz+dz); b.set(log,cx+dx,top,cz+dz)
        _disc(b,cx,cz,2,leaf,y=top+1,rng=rng)
    else:
        r=rad*S
        _blob(b,rng,cx,top+1,cz,r,1.6,r,leaf)
        _disc(b,cx,cz,max(1,r-1),leaf,y=top+3,rng=rng)
        if species=="cherry":
            for dx,dz in [(r,0),(-r,0),(0,r),(0,-r)]:
                b.set(leaf,cx+dx,top,cz+dz)
    if species=="mangrove":
        _disc(b,cx,cz,3,leaf,y=top+1,rng=rng)
    return species,log,leaf

def _spec(b,kind,style,feat,extra=None):
    spec={"kind":kind,"style":style,"features":feat,"materials":sorted({_base(s) for s in b.b.values()}),
          "size":_bbox(b.b) if b.b else [0,0,0],"block_count":len(b.b)}
    if extra: spec.update(extra)
    spec["markers"]=dict(b.mark)
    return spec

def _clean_label(kind, style):
    k = nice(kind)
    s = nice(style).strip()
    if k == "wall":
        parts = s.split()
        if len(parts) == 2 and parts[1] in ("x", "z", "L", "U"):
            prefix = {"x": "straight", "z": "straight", "L": "L-shaped", "U": "U-shaped"}[parts[1]]
            s = f"{prefix} {parts[0]}"
    s = re.sub(r"\ba frame\b", "A-frame", s)
    s = re.sub(r"\blean to\b", "lean-to", s)
    s = re.sub(r"\b(one|two) tier\b", r"\1-tier", s)
    sl, kl = s.lower(), k.lower()
    if sl.endswith(" " + kl) or sl == kl or (kl == "lamp" and "lamp" in sl):
        label = s
    elif kl == "campfire" and sl.endswith(" camp"):
        label = s[:-5] + " campfire"
    else:
        label = f"{s} {k}"
    return label, s

def _descs(kind,style,feat,mats,size):
    label, clean_style = _clean_label(kind, style)
    art = ("An" if re.match(r"^(?:[aeiou]|A-frame|L-shaped)", label, re.I)
           and not re.match(r"^(?:U-shaped|one\b)", label, re.I) else "A")
    m=", ".join(nice(x) for x in mats[:5])
    f=", ".join(feat) if feat else "plain form"
    short=f"{label}: {f}, mainly {m}."
    arch=(f"{art} {label} sized {size[0]} by {size[2]} in plan and {size[1]} high, "
          f"built mainly from {m}, with {f}.")
    cons=(f"- kind: {nice(kind)}; style: {clean_style}; materials include {m}; "
          f"features: {f}; bounding size {size[0]}x{size[1]}x{size[2]}.")
    return [short,arch,cons]

# ---------- wall ----------
def gen_wall(rng):
    b=B(); cx,cz=15,16
    pal=rng.choice([("cobblestone","mossy_cobblestone","stone_bricks","oak_fence_gate","castle"),
      ("stone_bricks","polished_andesite","mossy_stone_bricks","oak_door","castle"),
      ("sandstone","smooth_sandstone","cut_sandstone","oak_fence_gate","desert"),
      ("bricks","stone_bricks","cobblestone","spruce_door","brick"),
      ("cobbled_deepslate","deepslate_bricks","polished_deepslate","iron_door","dark"),
      ("mud_bricks","terracotta","smooth_sandstone","oak_fence_gate","mud"),
      ("prismarine","dark_prismarine","sea_lantern","oak_fence_gate","sea")])
    main,trim,cap,gateblk,sty=pal
    length=rng.randint(18,26); H=rng.randint(3,5)
    orient=rng.choice(["x","x","z","L","U"])
    gate_at=rng.randint(4,length-5); feats=[]
    def wall_run(x0,z0,dx,dz,n,gate_i,gate_h):
        for i in range(n):
            x,z=x0+dx*i,z0+dz*i; h=H
            if sty=="mud" and rng.random()<0.12: h=H-1
            for y in range(h):
                s=main if y>0 else trim
                if y==1 and rng.random()<0.08: s=trim
                b.set(s,x+xoff,y,z)
            if h>=H and i%2==0: b.set(cap,x,H,z)  # crenellations / cap course
            if i%6==0:
                b.fill(trim,x-0,y_dummy(z),z,x,y_dummy(z),z) if False else None
    def y_dummy(z): return 0
    # simpler explicit runs
    def run(x0,z0,dx,dz,n,gpos):
        for i in range(n):
            x,z=x0+dx*i,z0+dz*i
            isgate = (gpos is not None and abs(i-gpos)<=0)
            gh=3
            for y in range(H):
                if isgate and y<gh: continue
                b.set(main if y>0 else trim,x,y,z)
            if not isgate and i%2==0 and H>=3: b.set(trim,x,H,z)
            if i%6==3 and not isgate:
                px,pz=(x, z-1) if dx else (x-1, z)
                for yy in range(min(H,3)): b.set(trim,px,yy,pz)
            if i%7==3 and not isgate:  # pillar
                for y in range(H+1): b.set(trim,x if dx else x,z if dz else z,y) if False else None
                b.set(trim,x,H,z); b.set(cap,x,H+1,z) if H<H+1 else None
        return gpos
    if orient=="x":
        x0=cx-length//2; run(x0,cz,1,0,length,gate_at)
        # pillars with lanterns
        for px in (x0+2,x0+length-3):
            b.set(trim,px,H+1,cz); b.set("lantern",px,H+2,cz)
        feats+=["a gate opening","lantern-topped pillars"]
    elif orient=="z":
        z0=cz-length//2; run(cx,z0,0,1,length,gate_at)
        for pz in (z0+2,z0+length-3):
            b.set(trim,cx,H+1,pz); b.set("lantern",cx,H+2,pz)
        feats+=["a gate opening","lantern-topped pillars"]
    elif orient=="L":
        n1=length//2+4; n2=length//2
        run(cx-n1//2,cz+6,1,0,n1,gate_at//2)
        run(cx+n1//2,cz+6,0,-1,n2,None)
        feats+=["an L-shaped plan","a gate opening"]
    else: # U enclosing a small yard (still just a wall, no house)
        n1=length//2+4
        run(cx-n1//2,cz-5,1,0,n1,gate_at//2)
        run(cx-n1//2,cz-5,0,1,10,None); run(cx+n1//2,cz-5,0,1,10,None)
        feats+=["a U-shaped plan","a gate opening"]
    # gate furniture in the gap (front run is the gated one for x/z/L/U: placed on gated run)
    if orient=="x": gx,gz=x0+gate_at,cz; gdir="front"
    elif orient=="z": gx,gz=cx,z0+gate_at; gdir="left"
    elif orient=="L": gx,gz=cx-n1//2+gate_at//2,cz+6; gdir="front"
    else: gx,gz=cx-n1//2+gate_at//2,cz-5; gdir="front"
    if "door" in gateblk:
        b.set(gateblk+":"+gdir,gx,0,gz); b.set(gateblk+":"+gdir,gx,1,gz); feats.append("double-height wooden/iron doors")
        b.mark_at((gx,0,gz),_base(gateblk))
    else:
        b.set(gateblk+":"+gdir,gx,0,gz); feats.append("a fence gate"); b.mark_at((gx,0,gz),_base(gateblk))
    if orient in ("x","L","U"):
        b.set(main,gx,H,gz); b.set(trim,gx,H+1,gz)  # lintel above gate
        if rng.random()<0.6:
            b.set("red_wool",gx-1,H-1,gz-1); b.set("red_wool",gx+1,H-1,gz-1) if False else None
    feats.append("crenellated or capped top" if H>=3 else "flat top")
    if rng.random()<0.5:
        for px,pz in [(gx-2,gz),(gx+2,gz)]:
            if orient=="z": px,pz=gx,gz+(px-gx)
            b.set("torch",px,1,pz-1 if orient!="z" else pz)
    return b,_spec(b,"wall",sty+" "+orient,feats),pal

# ---------- tree ----------
def gen_tree(rng):
    b=B(); cx=rng.randint(13,17); cz=rng.randint(13,17)
    species,log,leaf=tree_at(b,rng,cx,cz)
    feats=[f"a {species} canopy"]
    _disc(b,cx,cz,1,"grass_block",0) if False else None
    for _ in range(rng.randint(2,6)):  # fallen leaves / grass tufts at base ring
        dx,dz=rng.randint(-3,3),rng.randint(-3,3)
        if (cx+dx,0,cz+dz) not in b.b: b.set(rng.choice(["short_grass",leaf,"fern"]),cx+dx,0,cz+dz)
    if rng.random()<0.4:
        sx,sz=cx+rng.choice([-3,3]),cz+rng.choice([-3,3]); b.set("flower_pot",sx,0,sz); b.set("red_tulip",sx,1,sz); feats.append("a potted tulip beside it")
    if species=="pale": feats.append("bare gnarled branches")
    return b,_spec(b,"tree",species+" tree",feats,{"species":species,"trunk":log,"leaves":leaf}),None

# ---------- path ----------
def gen_path(rng):
    b=B(); mat=rng.choice(["dirt_path","gravel","cobblestone","coarse_dirt"])
    alt={"dirt_path":"gravel","gravel":"cobblestone","cobblestone":"mossy_cobblestone","coarse_dirt":"dirt_path"}[mat]
    layout=rng.choice(["branching","branching","fork","winding","zigzag","arc","elbow","steps","cross","plaza","loop","stepping"])
    Wd=rng.choice([2,3,3,4]); feats=[layout+" layout",f"{nice(mat)} surface"]
    A=rng.randint(3,6); phase=rng.uniform(0,6.28); period=rng.randint(14,22)
    def put(x,z):
        if 0<=x<32 and 0<=z<32: b.set(mat if (x*3+z)%7 else alt,x,0,z)
    def band_x(x,zc,w):
        for dz in range(-w//2, w-w//2): put(x,zc+dz)
    def band_z(z,xc,w):
        for dx in range(-w//2, w-w//2): put(xc+dx,z)
    def stamp(points,w):
        pts=[]
        for a,bp in zip(points,points[1:]):
            n=max(1,max(abs(bp[0]-a[0]),abs(bp[1]-a[1])))
            for k in range(n+1): pts.append((round(a[0]+(bp[0]-a[0])*k/n), round(a[1]+(bp[1]-a[1])*k/n)))
        for (x,z) in pts:
            for dx in range(-w//2,w-w//2):
                for dz in range(-w//2,w-w//2): put(x+dx,z+dz)
        return pts
    def sine_pts(z0=15,amp=None,ph=None):
        amp=A if amp is None else amp; ph=phase if ph is None else ph
        return [(x, z0+int(round(amp*math.sin((x-2)/period*6.28+ph)))) for x in range(2,30)]
    def walk_pts(x0,z0,axis="x"):
        pts=[(x0,z0)]; x,z=x0,z0
        while x<28:
            x+=rng.randint(4,7); z=max(5,min(27,z+rng.randint(-4,4))); pts.append((min(x,29),z))
        return pts
    def branch_pts(sx,sz):
        dz=rng.choice([1,-1]); pts=[(sx,sz)]; x,z=sx,sz
        for _ in range(rng.randint(3,5)):
            z=max(2,min(30,z+dz*rng.randint(3,6))); x=max(2,min(30,x+rng.randint(-3,3))); pts.append((x,z))
        return pts
    if layout in ("winding","arc","zigzag","steps","elbow"):
        if layout=="winding": mpts=sine_pts()
        elif layout=="arc":
            d=rng.choice([1,-1]); mpts=[(x, 12+int(round(d*A*((x-2)/26)**2*2))) for x in range(2,30)]
            mpts=[(x,max(3,min(29,z))) for x,z in mpts]
        elif layout=="zigzag": mpts=walk_pts(2,rng.randint(10,20))
        elif layout=="steps":
            mpts=[]; z=rng.randint(9,13); d=rng.choice([1,-1])
            for seg in range(6):
                mpts.append((2+seg*5,z)); z=max(3,min(29,z+d*2)); mpts.append((2+seg*5+4,z))
        else:
            mx=rng.randint(11,20); ze=rng.choice([3,28]); mpts=[(2,15),(mx,15),(mx,ze)]
        stamp(mpts,Wd); feats.append("a "+layout+" main route")
    elif layout=="branching":
        mpts=walk_pts(2,rng.randint(11,19)) if rng.random()<0.5 else sine_pts(14,A*0.6)
        stamp(mpts,Wd)
        bi=rng.randint(len(mpts)//3, 2*len(mpts)//3); sx,sz=mpts[bi]
        stamp(branch_pts(sx,sz),max(2,Wd-1))
        _disc(b,sx,sz,Wd,alt,0)
        feats+=["a winding main route with a side branch","a widened junction"]
    elif layout=="fork":
        mpts=sine_pts(14,A*0.5); stamp(mpts,Wd)
        bi=len(mpts)//2; sx,sz=mpts[bi]
        ez=rng.choice([3,28]); stamp([(sx,sz),(min(29,sx+7),(sz+ez)//2),(29,ez)],max(2,Wd-1))
        feats.append("a fork splitting toward two corners")
    elif layout=="cross":
        jx=rng.randint(10,20); jz=rng.randint(10,20)
        for x in range(2,30): band_x(x,jz,Wd)
        for z in range(2,30): band_z(z,jx,Wd)
        _disc(b,jx,jz,Wd+1,alt,0); b.set(mat,jx,0,jz)
        feats.append("a widened junction medallion")
    elif layout=="plaza":
        r=rng.randint(6,9); _disc(b,15,15,r,mat,0)
        for x in range(15-r,16+r):
            for z in range(15-r,16+r):
                d=math.hypot(x-15,z-15)
                if r-1.2<d<=r: b.set(alt,x,0,z)
        b.set(alt,15,0,15)
        for ang in rng.sample([0,1,2,3],rng.randint(1,2)):
            dx,dz=[(1,0),(-1,0),(0,1),(0,-1)][ang]
            for s in range(r,r+10): put(15+dx*s,15+dz*s)
        feats.append("a contrasting ring and centre stone")
    elif layout=="loop":
        r=rng.randint(6,8)
        for x in range(15-r-2,15+r+3):
            for z in range(15-r-2,15+r+3):
                d=math.hypot(x-15,z-15)
                if r-1.5<d<=r+0.5: put(x,z)
        for s in range(0,12): put(15,15+r+s)
        feats.append("a circular loop path around a grass island")
    else: # stepping along a winding line
        mat="cobblestone"
        for i in range(10):
            x=3+i*3; zc=15+int(round(A*math.sin(i/9*3.14+phase)))
            b.set("cobblestone_slab",x,0,zc); b.set("cobblestone_slab",x+1,0,zc+ (1 if i%2 else -1))
        feats.append("stepping stones on grass")
    if layout not in ("plaza","loop","stepping"):
        cells=[p for p in list(b.b) if p[1]==0]
        for (x,y,z) in cells:
            if any((x+dx,y,z+dz) not in b.b for dx,dz in [(1,0),(-1,0),(0,1),(0,-1)]) and rng.random()<0.07: b.set(None,x,y,z)
    # surroundings: tufts/flowers off the path, lamps, signpost, bench, short fence
    pathcells=[p for p in b.b if p[1]==0]
    for _ in range(8):
        if not pathcells: break
        x,y,z=rng.choice(pathcells); dx,dz=rng.choice([(2,0),(-2,0),(0,2),(0,-2)])
        if (x+dx,0,z+dz) not in b.b and 0<=x+dx<32 and 0<=z+dz<32:
            b.set(rng.choice(["short_grass","poppy","dandelion","red_tulip","fern"]),(x+dx),0,(z+dz))
    if rng.random()<0.75 and pathcells:
        x,y,z=rng.choice(pathcells)
        if (x,0,z+2) not in b.b and (x,0,z+2) not in b.b: lamp_at(b,rng,x,z+2,rng.choice(["lantern","hanging","torch"])); feats.append("a lamp beside the path")
    if layout in ("branching","cross","fork") and rng.random()<0.8:
        sx=rng.randint(10,20); b.col("oak_log",sx,8,0,2); b.set("oak_log:x",sx-1,2,8); b.set("oak_log:x",sx+1,2,8); b.set("oak_sign:front",sx,2,7)
        feats.append("a wooden signpost at the junction")
    if rng.random()<0.45 and pathcells:
        x,y,z=rng.choice(pathcells)
        if (x-1,0,z) not in b.b and (x+1,0,z) not in b.b:
            b.set("oak_log:x",x,1,z+2); b.set("oak_slab:top",x,0,z+2) if False else b.set("oak_planks",x,1,z+2)
            b.col("oak_log",x-1,z+2,0,0); b.col("oak_log",x+1,z+2,0,0); feats.append("a plank bench beside the path")
    if rng.random()<0.4 and layout in ("winding","straight"):
        x0=rng.randint(5,20); z0=15-A-3 if rng.random()<0.5 else 15+A+3
        if 1<=z0<31:
            for x in range(x0,x0+rng.randint(4,6)): b.set("oak_fence",x,0,z0)
            feats.append("a short fence along one side")
    return b,_spec(b,"path",layout+" "+nice(mat).replace(" ","_"),feats,{"path_material":mat}),None

# ---------- bridge ----------
def gen_bridge(rng):
    b=B(); style=rng.choice(["plank","stone_arch","red_arc","humpback","suspension"])
    river_w=rng.randint(8,12); cx0=16-river_w//2; cx1=cx0+river_w-1
    ice=rng.choice(["water","water","water","ice"])
    z_lo,z_hi=rng.randint(7,10),rng.randint(22,25)
    for x in range(cx0,cx1+1):
        for z in range(z_lo,z_hi+1):
            if x in (cx0,cx1) and rng.random()<0.12: continue
            b.set(ice,x,0,z)
    for x in list(range(2,cx0))+list(range(cx1+1,30)):
        near = (cx0-3<=x<cx0) or (cx1<x<=cx1+3)
        for z in range(z_lo-2,z_hi+3):
            if near and 11<=z<=21:
                b.set("dirt",x,0,z); b.set("grass_block",x,1,z)
            elif 11<=z<=21 and rng.random()<0.05:
                b.set("grass_block",x,0,z)
    for x in (cx0,cx1):
        for z in range(12,22): b.set("stone_bricks",x,0,z)
    for _ in range(5):
        zx=rng.choice([cx0,cx1]); zz=rng.randint(z_lo+1,z_hi-1)
        b.col("sugar_cane",zx+1 if zx==cx0 else zx-1,zz,1,2)
    deck="oak_planks"; rail="oak_fence"
    if style in ("stone_arch","humpback"): deck="stone_bricks"; rail="cobblestone_wall" if False else "stone_brick_slab"
    if style=="red_arc": deck="crimson_planks"; rail="crimson_fence"
    if style=="suspension": deck="spruce_planks"; rail="spruce_fence"
    feats=[("a frozen ice river below" if ice=="ice" else "a water river below"),f"{nice(deck)} deck"]
    ramp=lambda x,y: b.set(deck+":top" if False else deck,x,y,14) or b.set(deck,x,y,15) or b.set(deck,x,y,16)
    def deckrow(x,y,zs=(13,14,15,16,17,18)):
        for z in zs: b.set(deck,x,y,z)
    if style=="plank":
        for x in range(6,27): deckrow(x,3)
        for x in (cx0,16,cx1):
            for z in (13,18): b.col("oak_log",x,z,0,2)
        for x in range(7,26): b.set("oak_log:x",x,4,13); b.set("oak_log:x",x,4,18)
        for x in range(8,26,3): b.set("oak_fence",x,4,13); b.set("oak_fence",x,4,18)
        for x in range(5,7): deckrow(x,2)
        for x in range(26,28): deckrow(x,2)
        feats+=["log railings","support posts in the river"]
    elif style=="stone_arch":
        for x in range(6,27):
            y=3+ (2 if cx0+2<x<cx1-2 else 0)
            deckrow(x,y)
            if x in (cx0,cx0+1,cx1-1,cx1):
                for z in (13,18): b.col("stone_bricks",x,z,0,y-1)
        # arch opening: side walls under deck leaving centre gap shown by posts only
        for x in range(7,26): b.set("stone_brick_slab:top",x,4,13); b.set("stone_brick_slab:top",x,4,18)
        feats+=["stone side arches","posts at both banks"]
    elif style=="red_arc":
        for i,x in enumerate(range(6,27)):
            y=3+int(round(2*math.sin(i/20*math.pi)))
            deckrow(x,y,(14,15,16,17))
            b.set("crimson_stairs:back" if False else "crimson_planks",x,y+1,14); b.set("crimson_planks",x,y+1,17)
        for x in range(6,27):
            y=3+int(round(2*math.sin((x-6)/20*math.pi)))
            b.set("crimson_fence",x,y+1,14); b.set("crimson_fence",x,y+1,17)
        for x in (6,26):
            for z in (14,17): b.col("crimson_stem",x,z,0,3)
        feats+=["a curved red deck","railings","tall end posts"]
    elif style=="humpback":
        for i,x in enumerate(range(6,27)):
            y=3+int(round(3*math.sin(i/20*math.pi)))
            deckrow(x,y,(13,14,15,16,17,18))
            if i%3==0: b.set("cobblestone_stairs:front",x,y-0,18)
        for x in range(6,27):
            y=3+int(round(3*math.sin((x-6)/20*math.pi)))
            b.set("stone_brick_slab",x,y+1,13); b.set("stone_brick_slab",x,y+1,18)
        feats+=["a humped stone deck","low stone parapets"]
    else: # suspension: towers + stepped cables, height/sag/material/width vary
        tower_h=rng.randint(7,11); sag=rng.randint(3,5)
        cable_mat=rng.choice(["dark_oak_log","dark_oak_log","iron_chain","spruce_log"])
        zs=rng.choice([(14,15,16,17),(13,14,15,16,17,18),(14,15,16)])
        for x in range(6,27): deckrow(x,3,zs)
        tower_xs=(7,25)
        for x in tower_xs:
            for z in (zs[0],zs[-1]):
                b.col("spruce_log",x,z,0,tower_h)
                b.set("spruce_log",x,tower_h+1,z)
            b.set("spruce_log:x",x,tower_h+1,zs[0])
        for x in range(7,26): b.set("spruce_fence",x,4,zs[0]) if x%2==0 else None; b.set("spruce_fence",x,4,zs[-1]) if x%2==0 else None
        def cable_run(xa,xb,ya,yb):
            xs=list(range(min(xa,xb),max(xa,xb)+1))
            for x in xs:
                f=(x-xa)/max(1,(xb-xa)); y=round(ya+(yb-ya)*f - sag*math.sin(math.pi*f)) if xa<xb else round(ya+(yb-ya)*f)
                yy=max(4,y)
                if yy>=5:
                    for z in (zs[0],zs[-1]): b.set(cable_mat+":x" if cable_mat.endswith("_log") else cable_mat,x,yy,z)
        if len(tower_xs)==2:
            cable_run(7,25,tower_h,tower_h)
            feats+=["twin log towers",f"stepped cables sagging {sag} blocks"]
        else:
            cable_run(7,16,3,tower_h); cable_run(16,25,tower_h,3)
            cable_run(5,16,3,tower_h); cable_run(16,27,tower_h,3)
            feats+=["a single central mast tower","cables fanning to both banks"]
        for x in range(8,26,3):
            for z in (zs[0],zs[-1]):
                if b.b.get((x,3,z)): b.set("iron_chain",x,4,z)
        feats+=["a flat plank deck",f"{sag} blocks of cable sag"]
    for x in (5,27):
        b.set("lantern",x,2,13); b.col("cobblestone",x,13,0,1)
    b.mark_at((16,3,15),_base(deck))
    return b,_spec(b,"bridge",style,feats,{"deck_material":_base(deck),"river_material":ice}),None

# ---------- rock ----------
def gen_rock(rng):
    b=B(); style=rng.choice(["boulders","cliff","arch","spires","balanced"])
    mat=rng.choice(["stone","cobblestone","granite","diorite","deepslate","calcite","mossy_cobblestone"])
    feats=[f"{nice(mat)} rock"]
    if style=="boulders":
        for (x,z,r,h) in [(13,14,3,2),(17,16,2,2),(14,19,2,1),(18,12,2,1)]:
            _blob(b,rng,x,1,z,r,h,r,mat)
        for (x,z) in [(12,13),(16,15),(14,19)]: b.set("cobblestone_stairs:front",x,3,z)
        for (x,z) in [(13,13),(17,14)]: b.set("cobblestone_slab",x,3,z)
        feats.append("a cluster of rounded boulders with stair and slab caps"); b.mark_at((13,2,14),mat)
    elif style=="cliff":
        for x in range(8,24):
            h=3+int(4*math.sin((x-8)/15*math.pi))+rng.randint(0,1)
            for z in range(13,20):
                if rng.random()<0.08: continue
                b.col(mat,x,z,0,h-1)
                if rng.random()<0.08: b.set("mossy_cobblestone" if mat!="mossy_cobblestone" else "stone",x,h-1,z)
        feats.append("a jagged cliff face")
    elif style=="arch":
        for x in (10,11,20,21):
            b.col(mat if x!=11 else "cobblestone",x,15,0,rng.randint(3,5))
        for x in range(10,22):
            if rng.random()<0.18: continue
            b.set(mat if x%3 else "cobblestone",x,5,15)
            if rng.random()<0.6: b.set(mat,x,6,15)
        b.set(mat,11,4,15); b.set(mat,20,4,15)
        feats.append("a natural stone arch with an opening"); b.mark_at((10,3,15),mat)
    elif style=="spires":
        for i,x in enumerate([9,14,19,23]):
            h=rng.randint(4,9)
            for y in range(h):
                r=2 if y<2 else 1
                _disc(b,x,15,r,mat,y=y,rng=rng)
        feats.append("tapered stone spires of different heights")
    else:
        _blob(b,rng,15,1,15,3,1.5,3,mat); _blob(b,rng,15,4,15,2,1.2,2,mat); b.set(mat,15,6,15); b.set(mat,15,7,15)
        feats.append("a balanced stack of stones")
    for _ in range(4):
        x,z=rng.randint(9,21),rng.randint(11,21)
        if (x,0,z) not in b.b: b.set(mat,x,0,z)
    return b,_spec(b,"rock",style,feats,{"rock_material":_base(mat)}),None

# ---------- hill ----------
def gen_hill(rng):
    b=B(); style=rng.choice(["grass","terraced","stony","dune","mossy","snowcap"])
    rx=rng.randint(8,11); rz=rng.randint(6,9); peak=rng.randint(5,8)
    topm={"grass":"grass_block","terraced":"grass_block","stony":"stone","dune":"sand","mossy":"grass_block","snowcap":"snow_block"}[style]
    moss_p=0.22
    if style=="mossy":
        topm=rng.choice(["grass_block","mossy_cobblestone","grass_block"]); moss_p=rng.uniform(0.12,0.45); rx=rng.randint(7,13)
    subm={"grass":"dirt","terraced":"dirt","stony":"stone","dune":"sand","mossy":"dirt","snowcap":"stone"}[style]
    cx,cz=16+rng.randint(-2,2),15+rng.randint(-2,2)
    geo=rng.choice(["ellipse","ellipse","ridge","twin","crater"])
    pcx,pcz=cx+rng.randint(-2,2),cz+rng.randint(-1,1)
    phase=rng.uniform(0,6.28)
    for x in range(cx-rx-1,cx+rx+2):
        for z in range(cz-rz-1,cz+rz+2):
            ang=math.atan2(z-cz,x-cx)
            edge=1+0.16*math.sin(ang*3+phase)+0.10*math.sin(ang*7+phase*2)
            d=math.hypot((x-cx)/rx,(z-cz)/rz)/edge
            if d>1: continue
            dp=math.hypot((x-pcx)/(rx*0.55),(z-pcz)/(rz*0.55))
            if geo=="ridge":
                zr=cz+int(round(3*math.sin((x-cx)/max(1,rx)*2+phase)))
                dzr=abs(z-zr)/rz
                h=int(round(peak*max(0.0,1-dzr**1.5)*(1-0.35*((x-cx)/rx)**2))) if abs(x-cx)<=rx else 0
            elif geo=="twin":
                best=0
                for tcx in (cx-4,cx+4):
                    dd=math.hypot((x-tcx)/(rx*0.6),(z-cz)/(rz*0.85))
                    best=max(best,peak*max(0.0,1-dd**1.5))
                h=int(round(best))
            elif geo=="crater":
                h=int(round(peak*max(0.0,1-abs(d-0.45)/0.55)))
            else:
                h=int(round(peak*max(0.0,1-d**1.5)))
            if dp<0.28 and geo=="ellipse": h=peak
            if style=="terraced": h=max(1,int(round(h/2))*2) if h>1 else 1
            h=max(1,min(peak,h))
            if rng.random()<0.06: h=max(1,h-1)
            for y in range(h): b.set(subm,x,y,z)
            tt="snow_block" if (style=="snowcap" and h>=peak-1) else topm
            if style=="mossy" and rng.random()<moss_p: tt="mossy_cobblestone"
            if style=="stony" and rng.random()<0.25: tt="cobblestone"
            b.set(tt,x,h-1,z)
    feats=[f"{peak} blocks at the highest point",("a snow-capped peak" if style=="snowcap" else style+" top")]
    for i in range(peak):
        x=cx-2+i; z=cz+rz-1-i*2
        if 0<=z<32 and (x,i,z) not in b.b: b.set("cobblestone_slab",x,i,z)
    feats.append("cobble steps up the front slope")
    if geo=="twin": pk=(cx-4,cz)
    elif geo=="crater": pk=(cx+rx//2,cz)
    elif geo=="ridge": pk=(cx,cz+int(round(3*math.sin(phase))))
    else: pk=(pcx,pcz)
    pkx,pkz=pk
    for y in range(peak-1): b.set(subm,pkx,y,pkz)
    b.set(topm if style!="snowcap" else "snow_block",pkx,peak-1,pkz)
    b.mark_at((pkx,peak-1,pkz), topm if style!="snowcap" else "snow_block")
    feats.append(geo+" form")
    return b,_spec(b,"hill",style,feats,{"peak_height":peak,"top_material":topm}),None

# ---------- market stall ----------
def gen_stall(rng):
    b=B(); cx,cz=15,15
    stripe=rng.choice([["red_wool","white_wool"],["blue_wool","white_wool"],["green_wool","yellow_wool"],["purple_wool","white_wool"],["orange_wool","white_wool"]])
    wood=rng.choice(["oak_planks","spruce_planks","dark_oak_planks"]); logm=wood.replace("planks","log")
    style=rng.choice(["canopy4","lean_to","a_frame","cart","market_frame"])
    goods=rng.choice(["melon","pumpkin","cake","hay","wool"])
    def good(x,y,z):
        if goods=="melon": b.set("melon",x,y,z)
        elif goods=="pumpkin": b.set("pumpkin",x,y,z)
        elif goods=="cake" and x%2==0: b.set("cake",x,y,z)
        elif goods=="hay": b.set("hay_block:x",x,y,z)
        else: b.set(rng.choice(stripe+["yellow_wool","cyan_wool"]),x,y,z)
    feats=[]
    if style=="canopy4":
        Wd=rng.randint(5,8); D=rng.randint(3,5); x0=cx-Wd//2; x1=x0+Wd-1; z0=cz-1; z1=z0+D-1
        for x in (x0,x1):
            for z in (z0,z1): b.col(logm,x,z,0,3)
        b.fill(wood,x0,1,z0,x1,2,z0); b.fill(logm,x0,0,z0,x1,0,z0); b.fill(wood,x0,2,z1,x1,3,z1)
        for x in range(x0,x1+1):
            for z in range(z0,z1+1): b.set(stripe[(x-x0)%2],x,4,z)
        for x in range(x0-1,x1+2): b.set(stripe[(x-x0)%2],x,4,z0-1)
        for x in range(x0,x1+1,2): b.set(stripe[(x-x0)%2],x,3,z0-1)
        for x in range(x0+1,x1): good(x,3,z0)
        feats+=["a striped canopy","a plank counter","goods on the counter"]
        b.set("barrel",x0-1,0,z0); b.set("barrel",x0-1,0,z0+1); b.set("hay_block:x",x1+1,0,z1)
        b.set("oak_sign:front",x1+1,2,z0); b.set("oak_log",x1+1,0,z0); b.col("oak_log",x1+1,z0,0,1)
        b.set("lantern:hanging",cx,3,z0-1); b.set("white_candle",x0+1,3,z0+1)
    elif style=="lean_to":
        Wd=rng.randint(5,7); x0=cx-Wd//2; x1=x0+Wd-1; zb=cz+2; zf=cz-2
        b.fill(wood,x0,0,zb,x1,3,zb)
        for x in (x0,x1): b.col(logm,x,zf,0,3)
        for i,z in enumerate(range(zf,zb+1)):
            y=3+ (1 if z>zf+1 else 0)
            for x in range(x0-1,x1+2): b.set(stripe[(x-x0)%2],x,y,z)
        b.fill(wood,x0,1,zf,x1,2,zf)
        for x in range(x0+1,x1): good(x,3,zf)
        b.set("barrel",x0-1,0,zf); b.set("composter",x1+1,0,zf+1)
        b.set("oak_sign:front",cx,3,zf-1); b.set("lantern:hanging",x0,2,zf-1)
        feats+=["a lean-to roof sloping from a back wall","a plank counter","goods on the counter"]
    elif style=="a_frame":
        Wd=rng.randint(5,6); D=rng.randint(4,5); x0=cx-Wd//2; x1=x0+Wd-1; z0=cz-2; z1=z0+D-1
        st0,st1=stripe[0]+"_stairs",stripe[1]+"_stairs"
        for z in range(z0,z1+1):
            b.set(st0+":left",x0,1,z); b.set(st1+":right",x1,1,z)
            b.set(st0+":left",x0+1,2,z); b.set(st1+":right",x1-1,2,z)
            b.set(stripe[(z-z0)%2] if (x1-x0)>3 else stripe[0],cx,3,z)
            if x1-x0>3: b.set(stripe[(x0+2-x0)%2],x0+2,3,z) if False else None
        b.fill(wood,x0+1,1,z0,x1-1,1,z0)
        for x in range(x0+2,x1): good(x,2,z0)
        b.set("barrel",x0-1,0,z0); b.set("hay_block:x",x1+1,0,z1)
        b.set("lantern:hanging",cx,2,z0-1)
        feats+=["an A-frame tent stall with striped slopes","goods at the open front"]
    elif style=="cart":
        x0,x1=cx-3,cx+2; z0,z1=cz-1,cz+1
        b.fill(wood,x0,1,z0,x1,1,z1)
        for x in (x0,x1):
            for z in (z0,z1): b.set(logm,x,0,z)
        for sx in (x0+1,x1-1):
            for z in (z0-1,z1+1): b.col("oak_log",sx,z,0,1); b.set("oak_slab",sx,1,z) if False else None
        b.set("oak_log:x",x0-2,0,cz-1); b.set("oak_log:x",x0-2,0,cz+1)
        for x in range(x0+1,x1):
            for z in range(z0,z1+1):
                if rng.random()<0.75: good(x,2,z)
        b.set("cake",cx,2,z0) if goods!="cake" else None
        b.col("spruce_log",cx,cz,2,4); _disc(b,cx,cz,2,stripe[0],5); b.set(stripe[1],cx,5,cz)
        b.set("lantern",cx,4,cz-1) if False else b.set("lantern:hanging",cx+1,3,cz)
        b.set("barrel",x0-1,0,z1)
        feats+=["a wheeled handcart with piled goods","a parasol disc on a pole"]
    else: # market_frame
        Wd=rng.randint(6,8); x0=cx-Wd//2; x1=x0+Wd-1; z0,z1=cz-2,cz+2
        for x in (x0,x1):
            for z in (z0,z1): b.col("stone_bricks",x,z,0,4)
        b.fill(wood.replace("planks","slab"),x0-1,5,z0-1,x1+1,5,z1+1)
        for x in range(x0-1,x1+2):
            b.set(stripe[(x-x0)%2],x,5,z0-1); b.set(stripe[(x-x0)%2],x,5,z1+1)
        b.fill(wood,x0,1,z0,x1,2,z0); b.fill(wood,x0,2,z1,x1,2,z1); b.fill(wood,x1,2,z0,x1,2,z1)
        for x in range(x0+1,x1): good(x,3,z0); good(x,3,z1)
        for x,z in [(x0,z0),(x1,z0),(x0,z1),(x1,z1)]: b.set("iron_chain",x,4,z); b.set("lantern:hanging",x,3,z)
        feats+=["a stone-pillared market frame","hanging lanterns at the corners","counters on two sides"]
    bases={_base(s) for s in b.b.values()}
    cols=[]
    for c in stripe:
        for cand in (c,c+"_stairs",c+"_slab"):
            if cand in bases and cand not in cols: cols.append(cand)
    return b,_spec(b,"stall",style.replace("_"," ")+" stall",feats,{"canopy_colors":cols,"goods":goods,"wood":_base(wood)}),None

# ---------- statue ----------
def _pedestal(b,rng,cx,cz,w=5,d=5,mat="stone_bricks"):
    b.fill(mat,cx-w//2,0,cz-d//2,cx+w//2,0,cz+d//2)
    b.fill("polished_andesite",cx-w//2+1,1,cz-d//2+1,cx+w//2-1,1,cz+d//2-1)
    return 2

STATUE_SUBJECTS=["horse","owl","dragon","fox","guardian","penguin","frog","mushroom","pig","bear","angel","golem"]

def gen_statue(rng):
    b=B(); cx,cz=15,15
    _occ=getattr(rng,"_occ",None)
    subject=STATUE_SUBJECTS[_occ % len(STATUE_SUBJECTS)] if _occ is not None else rng.choice(STATUE_SUBJECTS)
    stone=rng.choice(["polished_andesite","quartz_block","stone_bricks","smooth_quartz"])
    pw=rng.choice([5,7,7])
    if subject=="horse": pw=7; stone="stone_bricks"
    plume=rng.choice(["red_wool","blue_wool","gold_block"]); shield_col=rng.choice(["red_wool","blue_wool","green_wool"])
    base=_pedestal(b,rng,cx,cz,pw,pw,stone); feats=["a stepped stone pedestal"]
    def S(s,x,y,z): b.set(s,x,y,z)
    if subject in ("guardian","golem"):
        big = subject=="golem"; body=stone; accent="gold_block" if big else "iron_block"
        S(body,cx-1,base,cz); S(body,cx+1,base,cz); S(body,cx-1,base+1,cz); S(body,cx+1,base+1,cz)
        b.fill(body,cx-1,base+2,cz,cx+1,base+4,cz)
        b.set("black_concrete",cx,base+3,cz-1); b.set(accent,cx,base+2,cz-1)
        # arms
        b.col(body,cx-2,cz,base+2,base+4); b.col(body,cx+2,cz,base+2,base+4)
        # sword in right hand (viewer right = +x), pointing down-forward
        b.set("gold_block",cx+2,base+1,cz); b.set("iron_block",cx+2,base,cz); b.set("iron_block",cx+2,base-1 if base>1 else base,cz)
        if base-1<base: pass
        # shield centred on torso front
        b.fill("dark_oak_planks" if not big else "andesite",cx-1,base+2,cz-1,cx+1,base+3,cz-1); b.set(shield_col,cx,base+3,cz-1)
        # head + helmet + plume / moss
        b.fill(body,cx-1,base+5,cz,cx+1,base+6,cz)
        if big:
            b.set("glowstone",cx-1,base+5,cz); b.set("glowstone",cx+1,base+5,cz); b.set("mossy_cobblestone",cx,base+7,cz)
            b.set("black_concrete",cx,base+5,cz)
        else:
            b.set("black_concrete",cx-1,base+5,cz); b.set("black_concrete",cx+1,base+5,cz)
            b.set(plume,cx,base+7,cz); b.set(plume,cx,base+7,cz+1); b.set("iron_block",cx,base+7,cz-1)
        b.fill("gray_wool" if not big else "mossy_cobblestone",cx-1,base+2,cz+1,cx+1,base+4,cz+1)
        feats+=["a helmeted figure" if not big else "a blocky golem figure","a sword","a shield","a cape of grey wool" if not big else "glowing eyes"]
        b.mark_at((cx+2,base,cz),"iron_block")
    elif subject=="owl":
        mat=stone
        _blob(b,rng,cx,base+2,cz,1.6,2.2,1.6,mat)
        b.fill(mat,cx-1,base+3,cz,cx+1,base+4,cz)
        for dx in (-1,1):
            b.set("polished_andesite_slab",cx+dx,base+5,cz)
            b.set("cobblestone_stairs:front",cx+dx*2,base+1,cz); b.set("cobblestone_stairs:front",cx+dx*2,base+2,cz)
        b.set("gold_block",cx-1,base+4,cz); b.set("gold_block",cx+1,base+4,cz)
        b.set("orange_terracotta",cx,base+3,cz)
        b.set("oak_log:x",cx-1,base,cz-1); b.set("oak_log:x",cx+1,base,cz-1)
        feats+=["big gold eyes","ear tufts","a small orange beak","wings at its sides"]
        b.mark_at((cx-1,base+4,cz),"gold_block"); b.mark_at((cx,base+3,cz),"orange_terracotta")
    elif subject=="horse":
        mat="smooth_quartz"; dark="dark_oak_planks"
        for dx,dz in [(-3,0),(3,0),(-3,1),(3,1)]:
            b.col(mat,cx+dx,cz+dz,base,base+4)
        b.fill(mat,cx-5,base+5,cz,cx+5,base+6,cz+1)
        for dx in (-2,-1,0):
            for dz in (0,1): b.set("red_wool",cx+dx,base+7,cz+dz)
        for i2 in range(5):
            b.set(mat,cx+5+i2,base+6+i2,cz); b.set(mat,cx+5+i2,base+6+i2,cz+1)
            b.set(dark,cx+4+i2,base+7+i2,cz+1); b.set(dark,cx+4+i2,base+7+i2,cz)
        b.fill(mat,cx+8,base+10,cz,cx+10,base+11,cz+1)
        b.fill(mat,cx+11,base+10,cz,cx+11,base+10,cz+1)
        b.set("black_concrete",cx+9,base+11,cz)
        b.set(mat,cx+8,base+12,cz); b.set(dark,cx+8,base+12,cz+1); b.set(mat,cx+9,base+12,cz)
        for i2 in range(5):
            b.set(dark,cx-5-i2,base+6-i2,cz); b.set(dark,cx-5-i2,base+6-i2,cz+1)
        b.set(dark,cx-10,base,cz); b.set(dark,cx-10,base,cz+1)
        feats+=["a horse in profile facing right","a thick mane and tail","a saddle blanket"]
        b.mark_at((cx,base+7,cz),"red_wool"); b.mark_at((cx+11,base+10,cz),mat)
    elif subject=="frog":
        green="green_terracotta"
        _blob(b,rng,cx,base+1,cz,2,1.8,1.6,green)
        b.fill(green,cx-2,base+3,cz-1,cx+2,base+4,cz+1)
        for dx in (-1,1):
            b.set("white_wool",cx+dx,base+5,cz-1); b.set("black_wool",cx+dx,base+5,cz-2)
            b.set("green_terracotta_slab" if False else green,cx+dx,base+5,cz)
            b.set("green_terracotta",cx+dx,base,cz-2)
        for x in range(cx-1,cx+2): b.set("black_terracotta",x,base+3,cz-1)
        for y in (base+1,base+2):
            for x in range(cx-1,cx+2): b.set("white_terracotta",x,y,cz-2)
        feats+=["a frog facing front with bulging eyes","a wide mouth line and a pale belly"]
        b.mark_at((cx-1,base+5,cz-2),"black_wool")
    elif subject in ("fox","cat"):
        isfox=subject=="fox"
        mat="orange_terracotta" if isfox else "light_gray_terracotta"; lite="white_terracotta"
        eye="black_wool" if isfox else "green_wool"
        rows=[(0,-3,3),(1,-3,2),(2,-2,2),(3,-1,2)] if isfox else [(0,-2,3),(1,-2,2),(2,-1,1),(3,-1,1)]
        for dy,xa,xb in rows:
            b.fill(mat,cx+xa,base+dy,cz-1,cx+xb,base+dy,cz+1)
        hy=base+4
        b.fill(mat,cx+1,hy,cz-1,cx+3,hy+1,cz+1)
        if isfox:
            b.fill(mat,cx+4,hy,cz,cx+4,hy+1,cz); b.set("black_terracotta",cx+5,hy,cz)
        else:
            b.fill(mat,cx+1,hy+2,cz-1,cx+2,hy+2,cz+1)
            b.set(mat,cx+4,hy,cz); b.set(mat,cx+3,hy+1,cz-1)
        b.set(eye,cx+2,hy+1,cz-1)
        earm=("orange_wool_stairs:front" if isfox else "light_gray_wool_stairs:front")
        for dz in (-1,1): b.set(earm,cx+1,hy+2,cz+dz)
        if not isfox:
            for dz in (-1,1): b.set(mat,cx+1,hy+3,cz+dz)
        for dy in (1,2,3): b.set(lite,cx+2,base+dy,cz-1)
        if isfox:
            b.set(lite,cx+3,hy,cz-1)
            for x in range(cx-3,cx+2): b.set(mat,x,base,cz+2)
            b.set(lite,cx+2,base,cz+2); b.set(lite,cx+3,base,cz+1)
            feats+=["a sitting fox in profile facing right","pointed ears and a pointed snout","a bushy tail curled forward with a white tip"]
        else:
            for x in range(cx-2,cx+3): b.set(mat,x,base,cz+2)
            b.set(mat,cx+3,base,cz+1)
            feats+=["a sitting cat in profile facing right","pointed ears","a tail curled round its front paws"]
        b.mark_at((cx+2,hy+1,cz-1),eye)
    elif subject=="penguin":
        dark="black_terracotta"
        b.fill(dark,cx-2,base+1,cz-1,cx+2,base+2,cz+1)
        b.fill(dark,cx-1,base+3,cz-1,cx+1,base+5,cz+1)
        for y in range(base+1,base+4):
            for x in range(cx-1,cx+2): b.set("white_terracotta",x,y,cz-1)
        for dx in (-1,1): b.set("black_wool",cx+dx,base+5,cz-1)
        b.set("orange_terracotta",cx,base+4,cz-2)
        for sgn in (-1,1):
            b.set(dark,cx+sgn*3,base+2,cz)
            b.set("cobblestone_stairs:left" if sgn<0 else "cobblestone_stairs:right",cx+sgn*3,base+3,cz)
            b.set("orange_terracotta",cx+sgn,base,cz-2)
        feats+=["a penguin with a white belly","a small orange beak and flippers at its sides"]
        b.mark_at((cx,base+4,cz-2),"orange_terracotta")
    elif subject=="pig":
        mat="pink_terracotta"
        b.fill(mat,cx-2,base,cz,cx+2,base+2,cz+2)
        b.fill(mat,cx-2,base+2,cz-1,cx+2,base+4,cz+1)
        for dx in (-1,0,1):
            for dy in (2,3): b.set("pink_wool",cx+dx,base+dy,cz-2)
        b.set("black_wool",cx-1,base+3,cz-2); b.set("black_wool",cx+1,base+3,cz-2)
        for dx in (-1,1):
            b.set("black_wool",cx+dx,base+4,cz-1)
            b.set("pink_wool_stairs:left" if dx<0 else "pink_wool_stairs:right",cx+dx*2,base+5,cz)
            b.set(mat,cx+dx*2,base+4,cz)
        feats+=["a pig facing front","a protruding snout with two nostrils","floppy ears"]
        b.mark_at((cx-1,base+3,cz-2),"black_wool")
    elif subject=="bear":
        mat="brown_terracotta"
        b.fill(mat,cx-2,base,cz-1,cx-1,base+2,cz); b.fill(mat,cx+1,base,cz-1,cx+2,base+2,cz)
        b.fill(mat,cx-2,base+2,cz-1,cx+2,base+5,cz+1)
        for y in range(base+2,base+5):
            for x in range(cx-1,cx+2): b.set("white_terracotta",x,y,cz-1)
        for sgn in (-1,1):
            b.col(mat,cx+sgn*3,cz,base+2,base+4); b.set(mat,cx+sgn*2,base+8,cz)
            b.set("black_wool",cx+sgn,base+7,cz-1)
        b.fill(mat,cx-1,base+6,cz-1,cx+1,base+7,cz+1)
        b.fill("sandstone",cx-1,base+6,cz-2,cx+1,base+6,cz-2); b.set("black_wool",cx,base+6,cz-2)
        feats+=["a standing bear facing front","round ears and a pale snout"]
        b.mark_at((cx,base+6,cz-2),"black_wool")
    elif subject=="dragon":
        mat="deepslate_bricks" if False else "cobbled_deepslate"; wing="prismarine_bricks" if False else "dark_prismarine"
        _blob(b,rng,cx,base+1,cz,3,1.4,3,mat)
        for i in range(4): b.set(mat,cx,base+2+i,cz+1-i//2)
        b.fill(mat,cx-1,base+6,cz-1,cx+1,base+7,cz)
        b.set("bone_block",cx-1,base+8,cz); b.set("bone_block",cx+1,base+8,cz)
        b.set("red_wool",cx-1,base+6,cz-1); b.set("red_wool",cx+1,base+6,cz-1)
        b.set("orange_terracotta",cx,base+6,cz-2); b.set("bone_block",cx,base+5,cz-2)
        for sy in (3,4,5): b.set("bone_block",cx,sy+base,cz-1)
        for sgn in (-1,1):
            for i in range(0,8):
                b.set("prismarine",cx+sgn*(2+i),base+7,cz+1)
                if i<=5: b.set("prismarine",cx+sgn*(2+i),base+6,cz+1)
                if i<=4: b.set("prismarine",cx+sgn*(2+i),base+8,cz+1)
                if i<=2: b.set("prismarine",cx+sgn*(2+i),base+9,cz+1)
            b.set(mat,cx+sgn*4,base+2,cz+2)
        for i in range(3): b.set(mat,cx+3+i,base+1,cz+2-i)
        feats+=["a coiled body","horns and red eyes","big wings spread to both sides","a curling tail"]
        b.mark_at((cx,base+6,cz-2),"orange_terracotta"); b.mark_at((cx-1,base+8,cz),"bone_block")
    elif subject=="mushroom":
        b.fill("white_terracotta",cx-1,base,cz-1,cx+1,base+3,cz+1)
        b.set("black_wool",cx-1,base+2,cz-2); b.set("black_wool",cx+1,base+2,cz-2); b.set("black_wool",cx,base+1,cz-2)
        _disc(b,cx,cz,3,"red_terracotta",y=base+4,rng=rng); _disc(b,cx,cz,2,"red_terracotta",y=base+5,rng=rng)
        for dx,dz in [(-2,0),(1,1),(0,-2),(2,-1)]: b.set("white_terracotta",cx+dx,base+5 if abs(dx)<2 else base+4,cz+dz)
        b.set("red_wool",cx,base+6,cz)
        feats+=["a red spotted mushroom cap","a smiling face"]
        b.mark_at((cx,base+6,cz),"red_wool")
    else: # angel / winged guardian
        b.fill(stone,cx-1,base,cz,cx+1,base+4,cz); b.set("gold_block",cx,base+5,cz-1)
        b.fill(wingm:="quartz_block",cx-1,base+5,cz,cx+1,base+6,cz)
        b.set("gold_block",cx,base+7,cz)
        for sgn in (-1,1):
            for i in range(1,5): b.set(wingm,cx+sgn*(1+i),base+4,cz+1)
            for i in range(1,4): b.set(wingm,cx+sgn*(1+i),base+5,cz+1)
            for i in range(1,3): b.set(wingm,cx+sgn*(1+i),base+6,cz+1)
            b.set(wingm,cx+sgn*2,base+7,cz+1)
        b.set("gold_block",cx,base+2,cz-1)
        feats+=["a winged figure","layered wings spread behind","a gold orb held in front"]
        b.mark_at((cx,base+2,cz-1),"gold_block")
    return b,_spec(b,"statue",subject+" statue",feats,{"subject":subject}),None

# ---------- well ----------
def gen_well(rng):
    b=B(); cx,cz=15,15; stone=rng.choice(["cobblestone","stone_bricks","mossy_cobblestone"])
    wood=rng.choice(["oak_planks","spruce_planks","dark_oak_planks","cherry_planks"])
    stairs=wood.replace("planks","stairs")
    style=rng.choice(["round_roof","square_pyramid","open_frame","shelter_gable","sunken_apron"])
    feats=[]
    if style=="sunken_apron":
        ap=rng.choice([2,3,3]); b.fill("stone_brick_slab",cx-ap,0,cz-ap,cx+ap,0,cz+ap)
        b.fill("cobblestone",cx-2,0,cz-2,cx+2,0,cz+2)
        _disc(b,cx,cz,2,stone,1); _disc(b,cx,cz,2,stone,2)
        for dx,dz in [(2,0),(-2,0),(0,2),(0,-2)]: b.set("polished_andesite",cx+dx,3,cz+dz)
        b.set("water",cx,1,cz)
        b.set("iron_block",cx+2,4,cz)  # bucket resting on rim
        lx,lz=rng.choice([(4,4),(-4,4),(4,-4),(-4,-4),(5,0)])
        b.col("cobblestone",cx+lx,cz+lz,0,2); b.set("lantern",cx+lx,3,cz+lz)
        feats+=["a low stone rim on a slab apron","a bucket resting on the rim"]
        b.mark_at((cx,1,cz),"water"); b.mark_at((cx+lx,3,cz+lz),"lantern")
        return b,_spec(b,"well","sunken apron well",feats,{"stone":_base(stone),"wood":_base(wood)}),None
    if style=="square_pyramid":
        s=rng.choice([1,2])
        for x in range(cx-s-1,cx+s+2):
            for z in range(cz-s-1,cz+s+2):
                if max(abs(x-cx),abs(z-cz))==s+1: b.set(stone,x,0,z); b.set(stone,x,1,z)
        b.set("water",cx,0,cz); b.fill("water",cx-1,0,cz-1,cx+1,0,cz+1)
        for dx,dz in [(-s-1,-s-1),(s+1,-s-1),(-s-1,s+1),(s+1,s+1)]: b.col("dark_oak_log",cx+dx,cz+dz,0,4)
        for x in range(cx-s-2,cx+s+3):
            for z in range(cz-s-2,cz+s+3):
                r=max(abs(x-cx),abs(z-cz))
                if r<=s+1: b.set(wood,x,6+(s+1-r)//2 if False else 5,z)
        b.fill(wood,cx-s-2,5,cz-s-2,cx+s+2,5,cz+s+2)
        b.fill(stairs+":front",cx-s-1,6,cz-s-1,cx+s+1,6,cz+s+1)
        b.fill(wood,cx-s,7,cz-s,cx+s,7,cz+s)
        b.set("gold_block",cx,8,cz)
        for lx in (cx-s-1,cx+s+1):
            b.set("iron_chain",lx,4,cz-s-2); b.set("lantern:hanging",lx,3,cz-s-2)
        feats+=["a square stone rim","four corner posts","a stepped pyramid roof","hanging lanterns at the front posts"]
        b.mark_at((cx,0,cz),"water")
        return b,_spec(b,"well","square pyramid well",feats,{"stone":_base(stone),"wood":_base(wood)}),None
    if style=="open_frame":
        _disc(b,cx,cz,2,stone,0,rng=rng); _disc(b,cx,cz,2,stone,1,rng=rng)
        for dx,dz in [(2,0),(-2,0),(0,2),(0,-2),(1,1),(-1,-1),(1,-1),(-1,1)]: b.set(stone,cx+dx,2,cz+dz)
        b.set("water",cx,1,cz)
        for sx in (cx-2,cx+2): b.col("dark_oak_log",sx,cz,0,4)
        b.set("dark_oak_log:x",cx,5,cz)
        b.set("iron_chain",cx,4,cz); b.set("iron_block",cx,3,cz)
        b.set("lantern:hanging",cx+2,4,cz-1)
        feats+=["a circular stone rim","an open timber frame with a winding beam and hanging bucket (no roof)"]
        b.mark_at((cx,1,cz),"water"); b.mark_at((cx+2,4,cz-1),"lantern")
        return b,_spec(b,"well","open frame well",feats,{"stone":_base(stone),"wood":_base(wood)}),None
    # round_roof (posts+stairs roof) or shelter_gable (longer, stone gables)
    R=rng.choice([2,2,3]); long_roof = style=="shelter_gable"
    if rng.random()<0.5: _disc(b,cx,cz,R+1,"polished_andesite_slab",0)
    _disc(b,cx,cz,R,stone,0,rng=rng); _disc(b,cx,cz,R,stone,1,rng=rng)
    for dx,dz in [(R,0),(-R,0),(0,R),(0,-R),(1,1),(-1,-1),(1,-1),(-1,1)]:
        if abs(dx)<=R and abs(dz)<=R: b.set("mossy_cobblestone" if rng.random()<0.15 else stone,cx+dx,2,cz+dz)
    b.set("water",cx,1,cz)
    for sx in (cx-R,cx+R): b.col("dark_oak_log",sx,cz,0,5)
    b.set("dark_oak_log:x",cx,6,cz)
    bx=cx+rng.choice([-1,0,1])
    b.set("iron_chain",bx,5,cz); b.set("iron_block",bx,4,cz)
    span=4 if long_roof else 3
    for x in range(cx-span,cx+span+1):
        b.set(stairs+":front",x,6,cz-1); b.set(stairs+":back",x,6,cz+1); b.set(wood,x,7,cz)
    for sx in (cx-R,cx+R): b.set(stone,sx,6,cz)
    b.set("lantern:hanging",cx+R,5,cz-1)
    feats+=["a circular stone rim","two posts and a pitched roof","a hanging iron bucket block and lantern"]
    if long_roof: feats.append("an extended gabled shelter roof")
    b.mark_at((cx,1,cz),"water"); b.mark_at((cx+R,5,cz-1),"lantern")
    return b,_spec(b,"well",style.replace("_"," ")+" well",feats,{"stone":_base(stone),"wood":_base(wood)}),None

# ---------- fountain ----------
def gen_fountain(rng):
    b=B(); cx,cz=15,15; stone=rng.choice(["stone_bricks","polished_andesite","smooth_quartz","cobblestone"])
    style=rng.choice(["two_tier","one_tier","square","wall","octagon","sunken"])
    feats=["a stone basin","a water pool surface"]
    if style=="square":
        s=rng.randint(3,5)
        b.fill(stone,cx-s,0,cz-s,cx+s,1,cz+s); b.fill("water",cx-s+1,1,cz-s+1,cx+s-1,1,cz+s-1)
        ch=rng.randint(3,4)
        for dx,dz in [(-s,-s),(s,-s),(-s,s),(s,s)]: b.col(stone,cx+dx,cz+dz,0,ch-1); b.set("lantern",cx+dx,ch,cz+dz)
        b.col(stone,cx,cz,0,4); _disc(b,cx,cz,2,stone,5); b.set("water",cx,6,cz); b.set(rng.choice(["gold_block","lantern","glowstone"]),cx,7,cz)
        feats+=["four corner lantern posts","a raised centre basin"]
    elif style=="wall":
        b.fill(stone,cx-4,0,cz+3,cx+4,4,cz+3); b.fill("polished_andesite",cx-4,5,cz+3,cx+4,5,cz+3)
        b.set("lantern",cx,6,cz+3)
        _disc(b,cx,cz,3,stone,0); _disc(b,cx,cz,3,stone,1); _disc(b,cx,cz,2,"water",1)
        b.col(stone,cx,cz+3,0,3); b.set("water",cx,3,cz+2); b.set("dripstone_block",cx,2,cz+2)
        for sx in (cx-3,cx+3): b.set("lantern:hanging",sx,4,cz+2)
        feats+=["a back wall with a spout","a semicircular basin in front of it"]
    elif style=="octagon":
        _disc(b,cx,cz,4,stone,0); _disc(b,cx,cz,4,stone,1); _disc(b,cx,cz,3,"water",1)
        for dx,dz in [(4,0),(-4,0),(0,4),(0,-4)]: b.set("lantern",cx+dx,2,cz+dz)
        b.col(stone,cx,cz,0,3); _disc(b,cx,cz,2,stone,4); _disc(b,cx,cz,1,"water",4)
        b.col(stone,cx,cz,5,6); b.set(rng.choice(["gold_block","lantern"]),cx,7,cz)
        feats+=["a wide octagonal basin","lanterns on the rim","a raised upper tier"]
    elif style=="sunken":
        r=rng.randint(4,6); _disc(b,cx,cz,r,"water",0)
        for x in range(cx-r-1,cx+r+2):
            for z in range(cz-r-1,cz+r+2):
                d=math.hypot(x-cx,z-cz)
                if r+0.3<d<=r+1.3: b.set("stone_brick_slab",x,0,z)
        b.col(stone,cx,cz,0,2); b.set("lantern",cx,3,cz)
        feats+=["a flush ice pool with a slab rim","a low central lantern pillar"]
    elif style=="one_tier":
        br=rng.randint(3,5)
        _disc(b,cx,cz,br,stone,0); _disc(b,cx,cz,br,stone,1); _disc(b,cx,cz,br-1,"water",1)
        ph=rng.randint(3,5); b.col(stone,cx,cz,0,ph); b.set(rng.choice(["lantern","glowstone","gold_block"]),cx,ph+1,cz); b.set("polished_andesite",cx,ph+2,cz)
        feats.append("a central pillar topped by a lantern")
    else:
        br=rng.randint(3,5)
        _disc(b,cx,cz,br,stone,0); _disc(b,cx,cz,br,stone,1); _disc(b,cx,cz,br-1,"water",1)
        b.col(stone,cx,cz,0,3); _disc(b,cx,cz,2,stone,4); _disc(b,cx,cz,1,"water",4)
        b.col(stone,cx,cz,5,6); b.set("gold_block",cx,7,cz)
        feats+=["a second raised tier","a gold finial"]
    icepos=[pp for pp,v in b.b.items() if _base(v)=="water" and pp[1]<=1]
    if icepos: b.mark_at(icepos[0],"water")
    return b,_spec(b,"fountain",style+" fountain",feats,{"stone":_base(stone)}),None

# ---------- lamp post ----------
def gen_lamp(rng):
    b=B(); cx,cz=15,15
    style,light=lamp_at(b,rng,cx,cz)
    base_choice=rng.choice(["cobblestone","stone_bricks","polished_andesite"])
    if (cx,0,cz) in b.b and rng.random()<0.7: b.set(base_choice,cx,0,cz)
    feats=[f"a {style} lamp post",f"a {nice(light)} light"]
    if rng.random()<0.5:
        ox,oz=rng.choice([(4,0),(-4,0),(0,4),(0,-4),(3,3),(-3,-3)])
        lamp_at(b,rng,cx+ox,cz+oz,"torch"); feats.append("a smaller torch lamp beside it")
    if rng.random()<0.5:  # square slab pad under the post
        b.fill("stone_brick_slab",cx-1,0,cz-1,cx+1,0,cz+1); feats.append("a square stone slab pad")
    if rng.random()<0.45 and style in ("lantern","glass","mushroom"):
        b.set("iron_chain",cx+1,3,cz); b.set("lantern:hanging",cx+1,2,cz); feats.append("a smaller hanging lantern on its side")
    if style=="lantern": b.mark_at((cx,5,cz),"glowstone")
    elif style=="hanging": b.mark_at((cx-1,3,cz),"lantern")
    elif style=="torch": b.mark_at((cx,3,cz),"campfire")
    elif style=="mushroom": b.mark_at((cx,4,cz),"glowstone")
    else: b.mark_at((cx,4,cz),"sea_lantern")
    return b,_spec(b,"lamp",style+" lamp post",feats,{"light":light}),None

# ---------- tower ----------
def gen_tower(rng):
    b=B(); cx,cz=15,15; style=rng.choice(["crenellated","cone_roof","broken","banner"])
    mat=rng.choice(["stone_bricks","cobblestone","mossy_stone_bricks","deepslate_bricks"])
    trim="polished_andesite"; H=rng.randint(10,14); hw=rng.choice([2,2,3])
    sub=rng.choice(["jagged","split","leaning","stump","ivy"]) if style=="broken" else ""
    hh=(H//2 if sub=="stump" else H)
    feats=["narrow window slits","corner pillars for depth"]
    if sub: feats.append({"jagged":"a jagged broken top","split":"a cracked split down one corner","leaning":"a leaning upper section","stump":"a short broken stump","ivy":"ivy and moss over the break"}[sub])
    for y in range(hh):
        xoff=1 if (sub=="leaning" and y>=2*hh//3) else 0
        hz=3 if y<H//2 else 2
        for x in range(cx-hw,cx+hw+1):
            for z in range(cz-hz,cz+hz+1):
                if max(abs(x-cx)//1,0)==99: pass
                if abs(x-cx)<hw and abs(z-cz)<hz: continue
                if style=="broken" and sub=="jagged" and y>hh-3 and rng.random()<0.4: continue
                if sub=="split" and abs(x-cx)==hw and abs(z-cz)==hz and y>2: continue
                s=trim if (y%4==3 or abs(x-cx)==hw and abs(z-cz)==hz) else mat
                if y==0: s="cobblestone"
                if y==1 and abs(x-cx)==hw and abs(z-cz)==hz: s=trim
                b.set(s,x,y,z)
        if y in (3,6,9): b.set("iron_bars",cx+xoff,y,cz-hz); b.set("iron_bars",cx+xoff,y+1,cz-hz) if y<hh-1 else None
        if y in (4,8): b.set("glass_pane",cx-hw+xoff,y,cz)
    for y in (1,2): b.set("dark_oak_door:front",cx,y,cz-3)
    if sub=="ivy":
        for _ in range(7):
            vx=rng.randint(cx-hw,cx+hw); vy=rng.randint(2,max(3,hh-2))
            if rng.random()<0.5: b.set("vine",vx,vy,cz-4)
            else: b.set("vine",cx-hw-1,vy,cz+rng.randint(-2,2))
    if sub in ("split","stump","jagged"):
        for (rx,rz) in [(cx-hw-1,cz-4),(cx+hw+1,cz-3),(cx-1,cz+5)]:
            _blob(b,rng,rx,0,rz,1,0.8,1,"cobblestone")
    b.fill(trim,cx-1,0,cz-5,cx+1,0,cz-4)
    for sx in (cx-2,cx+2):
        b.col("cobblestone",sx,cz-4,0,1); b.set("torch",sx,2,cz-4)
    hz_top=2
    if style=="cone_roof":
        for i in range(3):
            y=H+i; hx=hw+1-i; hz=3-i
            for x in range(cx-hx,cx+hx+1):
                for z in range(cz-hz,cz+hz+1):
                    if max(abs(x-cx),abs(z-cz))<=max(hx,hz): b.set("dark_oak_planks",x,y,z)
        b.set("gold_block",cx,H+3,cz); feats.append("a square cone roof")
    elif style=="crenellated":
        for x in range(cx-hw,cx+hw+1):
            for z in range(cz-hz_top,cz+hz_top+1):
                if (x+z)%2==0 and (abs(x-cx)==hw or abs(z-cz)==hz_top): b.set(mat,x,H,z)
        feats.append("a crenellated top")
    elif style=="banner":
        for x in range(cx-hw,cx+hw+1):
            for z in range(cz-hz_top,cz+hz_top+1):
                if abs(x-cx)==hw or abs(z-cz)==hz_top: b.set("oak_log",x,H,z)
        for yy in range(5,10):
            hzb=3 if yy<H//2 else 2
            b.set("red_wool",cx,yy,cz-hzb-1)
        b.set("white_wool",cx,7,cz-3)
        feats.append("a hanging red banner on the front")
    else:
        feats.append("a broken jagged top")
        b.set(mat,cx-2,0,cz-4); b.set(mat,cx+1,0,cz-4)
    b.mark_at((cx,1,cz-3),"dark_oak_door")
    return b,_spec(b,"tower",style+" tower",feats,{"material":mat,"height":hh}),None

def _ruin_wall(b,rng,x0,z0,dx,dz,n):
    h=rng.randint(4,6)
    for i in range(n):
        hh=max(1,h-i//2-rng.randint(0,1))
        for y in range(hh): b.set(rng.choice(["mossy_stone_bricks","cracked_stone_bricks","stone_bricks"]),x0+dx*i,y,z0+dz*i)
    return h

# ---------- ruin ----------
def gen_ruin(rng):
    b=B(); style=rng.choice(["courtyard","temple","tower_stump","columns","aqueduct"])
    stone=rng.choice(["mossy_stone_bricks","stone_bricks","mossy_cobblestone"])
    feats=["broken mossy/cracked stone","fallen rubble"]
    def rubble(n=5):
        for _ in range(n):
            x,z=rng.randint(8,24),rng.randint(9,24); _blob(b,rng,x,0,z,1,0.8,1,rng.choice(["cobblestone","mossy_cobblestone","stone"]))
    def vine(x,z):
        b.set("vine",x,2,z); b.set("vine",x,1,z)
    if style=="courtyard":
        _ruin_wall(b,rng,8,10,1,0,12); _ruin_wall(b,rng,8,10,0,1,9); _ruin_wall(b,rng,19,13,0,1,5); _ruin_wall(b,rng,16,19,1,0,4)
        for x,z in [(20,17),(14,19)]:
            hh=rng.randint(3,5); b.col("stone_bricks",x,z,0,hh-1); b.set("polished_andesite",x,hh,z)
        for x in range(13,18): b.set("stone_bricks",x,5,19)
        b.set("stone_bricks",12,0,16); b.set("stone_bricks",13,0,16); b.set("chiseled_stone_bricks",15,0,21)
        for x,z in [(9,11),(18,12),(11,18)]: vine(x,z-1)
        for wx in (11,17):
            b.set("iron_bars",wx,2,10); b.b.pop((wx,3,10),None)
        for gx in (14,17): b.col("stone_bricks",gx,19,0,2)
        for gx in range(14,17): b.set("stone_bricks",gx,3,19)
        feats+=["fragmentary courtyard walls","a standing gateway with a lintel","window openings with iron bars"]
    elif style=="temple":
        b.fill(stone,8,0,10,23,0,21); b.fill("polished_andesite",9,1,11,22,1,20)
        for i in range(3): b.fill("stone_brick_slab",12-i,0,23-i,19+i,0,23-i) if i==0 else b.set("stone_brick_slab",15,0,23-i)
        for x in (10,15,21):
            for z in (12,19):
                hh=rng.randint(3,5) if rng.random()<0.7 else 2
                b.col(stone,x,z,2,hh+1); b.set("polished_andesite",x,hh+2,z)
        b.set("stone_bricks:x" if False else "stone_bricks",13,6,19); b.set("stone_bricks",14,6,19); b.set("stone_bricks",15,6,19)
        for x in range(11,21):
            b.set(stone,x,3,11); 
            if rng.random()<0.7: b.set(stone,x,4,11)
        b.set("stone_bricks",12,0,15); b.set("stone_bricks:x" if False else "stone_bricks",13,0,15)
        vine(10,11); feats.append("a raised temple platform with standing columns")
    elif style=="tower_stump":
        cx,cz=15,15; H=rng.randint(5,7)
        for y in range(H):
            for x in range(cx-3,cx+4):
                for z in range(cz-3,cz+4):
                    if max(abs(x-cx),abs(z-cz))<3: continue
                    if y>=H-2 and rng.random()<0.45: continue
                    if y<3 and x==cx and z==cz-3: continue
                    b.set(stone if (x+y)%5 else "cracked_stone_bricks",x,y,z)
        _ruin_wall(b,rng,cx+3,cz,1,0,6)
        for x,z in [(cx-4,cz+2),(cx+3,cz-4),(cx-2,cz+5)]:
            b.set(stone,x,0,z); b.set(stone,x,1,z) if rng.random()<0.5 else None
        vine(cx-3,cz-1); feats.append("a broken round tower stump with a doorway gap")
    elif style=="columns":
        for x in range(9,24):
            for z in range(11,22):
                if rng.random()<0.35: b.set(rng.choice(["stone_brick_slab","cobblestone_slab","polished_andesite_slab"]),x,0,z)
        for (x,z) in [(10,12),(14,12),(19,12),(11,20),(17,20),(22,16)]:
            if z==12:
                b.col(stone,x,z,0,4); b.set("polished_andesite",x,5,z); continue
            r=rng.random()
            if r<0.45:
                hh=rng.randint(3,5); b.col(stone,x,z,0,hh-1); b.set("polished_andesite",x,hh,z)
            elif r<0.75:
                b.set("stone_bricks",x,0,z); b.set("stone_bricks",x+1,0,z); b.set("polished_andesite_slab",x+2,0,z)
            else: b.set(stone,x,0,z)
        for bx in range(10,20):
            if bx!=16: b.set("stone_bricks",bx,6,12)
        vine(10,12); feats+=["standing and fallen columns on broken paving","an architrave beam joining the tall back columns"]
    else: # aqueduct
        for px in (8,13,18,23):
            b.col(stone,px,15,0,4); b.col(stone,px,16,15,0,4) if False else b.col(stone,px,16,0,4)
        for x in range(8,24):
            if 15<=x<=17: continue
            b.set(stone,x,5,15); b.set(stone,x,5,16)
            if rng.random()<0.6: b.set(stone,x,6,15)
        for x in (16,17):
            b.set(stone,x,0,15); b.set(stone,x,0,16)
        b.set("stone_bricks",14,0,17); b.set("chiseled_stone_bricks",19,0,13)
        vine(8,14); feats.append("a broken aqueduct with missing spans")
    rubble(4)
    # weathering pass: the description always claims mossy/cracked stone, so make sure some is there
    if not any("mossy" in s or "cracked" in s for s in b.b.values()):
        for p,s in sorted(b.b.items()):
            if s=="stone_bricks" and rng.random()<0.3: b.b[p]="cracked_stone_bricks"
            elif s=="cobblestone" and rng.random()<0.5: b.b[p]="mossy_cobblestone"
    b.mark_at((12,0,14),"stone_bricks") if (12,0,14) in b.b else None
    return b,_spec(b,"ruin",style.replace("_"," ")+" ruin",feats,{"material":stone}),None

# ---------- dock ----------
def gen_dock(rng):
    b=B(); style=rng.choice(["straight","T","L","finger"])
    ice=rng.choice(["water","water","water","water","ice"])
    for x in range(11,29):
        for z in range(11,29):
            if (x==11 or z==11) and rng.random()<0.25: continue
            b.set(ice,x,0,z)
    for x in range(3,11):
        for z in range(11,30):
            b.set("sand",x,0,z)
            if x>=8 and rng.random()<0.7: b.set("sand",x,1,z)
    for zz in range(13,28,4): b.col("sugar_cane",10,zz,1,2)
    if ice=="ice":
        for _ in range(4): b.set("snow_block",rng.randint(18,27),0,rng.randint(13,27)) if (rng.randint(18,27),0,rng.randint(13,27)) not in b.b else None
    wood=rng.choice(["oak_planks","spruce_planks","dark_oak_planks"]); logm=wood.replace("planks","log")
    feats=[("a plank pier over a frozen ice surface" if ice=="ice" else "a plank pier over water"),"support posts"]
    if style=="straight":
        endl=rng.randint(24,28); dw=rng.choice([2,3,3,4])
        b.fill(wood,10,2,12,10+dw-1,2,endl)
        for z in range(12,endl,4):
            for x in (10,10+dw-1): b.col(logm,x,z,0,1)
        if rng.random()<0.5:
            _disc(b,10+dw//2,endl-1,3,wood,2)
        else:
            b.fill(wood,9,2,endl-2,10+dw,2,endl)
    elif style=="T":
        pw=rng.randint(4,6); b.fill(wood,14,2,10,16,2,24); b.fill(wood,15-pw,2,22,15+pw,2,24)
        for x,z in [(14,11),(16,18),(10,23),(20,23)]:
            for xx in (x,x+ (2 if x<16 else 0)): b.col(logm,xx,z,0,1)
    elif style=="finger":
        b.fill(wood,9,2,12,18,2,17)
        b.fill(wood,9,2,17,10,2,27); b.fill(wood,17,2,17,18,2,27)
        for x,z in [(9,13),(18,13),(10,26),(17,26)]: b.col(logm,x,z,0,1)
        feats.append("twin finger piers with a boat moored between them")
    else:
        endl=rng.randint(21,26); arm=rng.randint(17,22); b.fill(wood,10,2,12,12,2,24); b.fill(wood,10,2,22,arm,2,24)
        for x,z in [(11,14),(11,20),(18,23)]: b.col(logm,x,z,0,1)
    for z in range(13,27,4): b.col(logm,9,z,0,1)
    b.set("barrel",10,3,25); b.set("barrel",11,3,25); b.set("hay_block:x",13,3,26)
    b.col("dark_oak_log",9,26,0,5); b.set("lantern",9,6,26); feats.append("a lantern post at the end")
    b.mark_at((9,6,26),"lantern")
    # tied mini boat alongside
    bx,bz=(12,20) if style=="finger" else (14,24)
    for i,x in enumerate(range(bx,bx+5)):
        widths={0:1,1:3,2:3,3:3,4:1}[i]
        for dz in range(widths): b.set(wood,x,1,bz+dz)
        b.set(logm,x,2,bz); b.set(logm,x,2,bz+widths-1)
    feats.append("a small tied-up boat beside the pier")
    return b,_spec(b,"dock",style+" dock",feats,{"river_material":ice,"wood":_base(wood)}),None

# ---------- boat ----------
def gen_boat(rng):
    b=B(); style=rng.choice(["sailboat","rowboat","cargo","canoe"])
    ice=rng.choice(["water","water","water","water","ice"]); wood=rng.choice(["oak_planks","spruce_planks","dark_oak_planks","cherry_planks"])
    logm=wood.replace("planks","log")
    trimlog=rng.choice(["dark_oak_log","spruce_log","oak_log"])
    b.fill(ice,4,0,8,28,0,24)
    feats=[f"a {style} hull on {'ice' if ice=='ice' else 'water'}"]
    # hull along x, tapered ends, hollow top
    HL=rng.choice([14,16,16,18]); mastx=8+HL//2; wide_hull=rng.random()<0.3
    for i,x in enumerate(range(8,8+HL)):
        w=1 if i in (0,HL-1) else (3 if i in (1,HL-2) else (3 if style=="canoe" else (7 if wide_hull else 5)))
        z0=15-w//2
        for z in range(z0,z0+w): b.set(wood,x,1,z)
        for z in (z0,z0+w-1):
            b.set(trimlog,x,2,z)
            if w>1: b.set(logm,x,3,z) if i in (3,7,11) else None
    for x in (8+HL//4,mastx,8+3*HL//4): b.set("oak_slab",x,2,15)  # bench slabs (bottom)
    if style=="canoe":
        for dx in (mastx-3,mastx+2):
            b.set("oak_fence",dx,2,12); b.set("oak_log:x",dx,2,11)
            b.set("oak_fence",dx,2,18); b.set("oak_log:x",dx,2,19)
        feats+=["paddles resting on both sides","a long narrow double-ended hull"]
    elif style=="rowboat":
        for dx,dz,ax in [(mastx-3,-2,"z"),(mastx-3,2,"z"),(mastx+2,-2,"z"),(mastx+2,2,"z")]:
            b.set("oak_fence",dx,2,15+dz); b.set("oak_log:x",dx,2,15+dz+ (1 if dz>0 else -1))
        feats+=["bench seats","oars sticking out at the sides"]
    else:
        b.col(logm,mastx,15,2,8)
        sail="white_wool" if style=="sailboat" else "yellow_wool"
        flag=rng.choice(["red_wool","blue_wool"]); sailw=rng.randint(1,3)
        pattern=rng.choice(["solid","stripes","bands"]); stripe2=rng.choice(["red_wool","blue_wool","green_wool"])
        for y in range(4,4+rng.randint(4,6)):
            for x in range(mastx-sailw,mastx+sailw+1):
                if style=="cargo" and (x+y)%3==0: continue
                cell=sail
                if pattern=="stripes" and x%2: cell=stripe2
                if pattern=="bands" and y%2: cell=stripe2
                b.set(cell,x,y,14)
        feats.append("a "+pattern+" wool sail")
        if rng.random()<0.45:
            for cx_ in range(mastx+3,mastx+6):
                for cz_ in (14,16):
                    b.set(wood,cx_,3,cz_); b.set(wood,cx_,2,cz_)
                b.set(wood,cx_,3,15)
                for cz_ in (14,15,16): b.set(wood,cx_,4,cz_)
            feats.append("a small stern cabin")
        fy=b.b and max(yy for (xx,yy,zz) in b.b if zz==14 and xx==mastx)
        b.set(flag,mastx,(fy or 8)+1,14); b.set(flag,mastx+1,(fy or 8)+1,14)
        feats+=["a mast and a wool sail","a small red flag"]
        b.mark_at((mastx,(fy or 8)+1,14),flag)
    if style=="cargo":
        b.set("barrel",9,2,15); b.set("hay_block:x",mastx+4,2,15); b.set("barrel",mastx+4,2,16)
        feats.append("barrels and hay as cargo")
    b.set("lantern",9,3,17); b.col(logm,9,17,0,2)
    b.mark_at((8,1,15),_base(wood))
    return b,_spec(b,"boat",style,feats,{"river_material":ice,"wood":_base(wood)}),None

# ---------- campfire ----------
def gen_campfire(rng):
    b=B(); cx,cz=16,16; style=rng.choice(["pit_seats","cooking","lean_to","sleeping_arc"])
    cloth=rng.choice(["white_wool","yellow_wool","green_wool","orange_wool","red_wool"])
    R=rng.choice([2,3])
    feats=["a stone-ringed campfire"]
    fire_kind=rng.choice(["campfire","campfire","campfire","soul_campfire"])
    _disc(b,cx,cz,R+1,"coarse_dirt",0)
    for dx in range(-R-1,R+2): b.set("cobblestone_slab",cx+dx,0,cz+R+2) if rng.random()<0.6 else None
    if fire_kind=="soul_campfire":
        b.set("dirt",cx,1,cz); b.set("soul_campfire:front",cx,2,cz)
        feats.append("a soul campfire with blue flames")
    else:
        b.set("dirt",cx,1,cz); b.set("campfire:front",cx,2,cz)
        feats.append("a raised campfire block at the centre of the stone ring")
    for dx,dz in [(R,0),(-R,0),(0,R),(0,-R),(1,1),(-1,-1),(1,-1),(-1,1),(R,R//2),(-R,-R//2)]:
        if abs(dx)<=R and abs(dz)<=R: b.set("cobblestone",cx+dx,1,cz+dz)
    for dx,dz in [(1,1),(-1,-1)]: b.set("oak_log:z",cx+dx,1,cz+dz)
    def seat_log(x,z,ax):
        for d in (-1,0,1): b.set(f"oak_log:{ax}",x+(d if ax=="x" else 0),0,z+(d if ax=="z" else 0))
    def stump(x,z):
        b.col("oak_log",x,z,0,1)
    def bedroll(x,z):
        b.set(cloth+"_slab",x,0,z); b.set("white_wool_slab",x,0,z+ (1 if z<cz else -1))
    if style=="pit_seats":
        seat_log(cx,cz+R+1,"x"); seat_log(cx-R-1,cz,"z"); seat_log(cx+R+1,cz,"z")
        bedroll(cx-4,cz-2); bedroll(cx+4,cz+2); stump(cx+3,cz-3); stump(cx-3,cz+3)
        feats+=["log seats on three sides","bedrolls and stumps"]
    elif style=="cooking":
        for dx,dz in [(-R,1),(R,1),(0,R)]:
            b.set("dark_oak_log",cx+dx,1,cz+dz); b.set("dark_oak_log",cx+dx,2,cz+dz)
        b.set("dark_oak_log",cx,3,cz+R-1); b.set("iron_chain",cx,2,cz+R-1)
        b.set("iron_block",cx,1,cz+R-1)
        seat_log(cx,cz+R+2,"x"); b.set("barrel",cx-R-2,0,cz+1); b.set("barrel",cx-R-2,0,cz+2)
        b.set("hay_block:x",cx+R+2,0,cz+1); stump(cx+R+2,cz-1)
        feats+=["a cooking tripod behind the fire","barrels and hay stores"]
    elif style=="lean_to":
        for sgn in (-1,1):
            b.col("dark_oak_log",cx+sgn*3,cz+R+3,0,3)
            b.col("dark_oak_log",cx+sgn*3,cz+R,0,1)
        for i,z in enumerate(range(cz+R+3,cz+R-1,-1)):
            y=4-i
            for x in range(cx-3,cx+4): b.set(cloth,x,y,z) if i==0 else b.set(cloth+"_slab",x,y,z)
        bedroll(cx-2,cz+R+1); bedroll(cx+1,cz+R+1); seat_log(cx,cz-R-1,"x"); stump(cx+3,cz-R+1)
        feats+=["a lean-to wool shelter behind the fire","bedrolls under it"]
    else:
        for ang in range(5):
            a=ang/4*2.2-1.1
            x=cx+int(round((R+2)*math.sin(a))); z=cz+int(round((R+2)*math.cos(a)))
            bedroll(x,z)
        stump(cx-R-2,cz-1); stump(cx+R+2,cz-1)
        b.col("dark_oak_log",cx-R-2,cz-3,0,2); b.set("lantern",cx-R-2,3,cz-3)
        feats+=["bedrolls in an arc around the fire","a lantern stump"]
    for _ in range(4): b.set("short_grass",rng.randint(8,24),0,rng.randint(8,24))
    b.set("barrel",cx+4,0,cz-3) if (cx+4,0,cz-3) not in b.b else None
    b.mark_at((cx,2,cz),fire_kind)
    return b,_spec(b,"campfire",style.replace("_"," ")+" camp",feats,{"tent_cloth":cloth,"layout":style}),None

# ---------- garden ----------
def gen_garden(rng):
    b=B(); style=rng.choice(["rect_cross","long_beds","round","orchard","terraced"])
    fence=rng.choice(["oak_fence","spruce_fence","birch_fence"])
    gate=fence.replace("fence","fence_gate")
    crops=rng.choice(["wheat","carrots","potatoes","mixed"])
    flowers=["poppy","dandelion","red_tulip","orange_tulip","pink_tulip","cornflower","oxeye_daisy"]
    feats=[]
    def crop():
        return crops if crops!="mixed" else rng.choice(["wheat","carrots","potatoes","beetroots"])
    def tall_flower(x,z,y0=1):
        sp=rng.choice(["sunflower","lilac","rose_bush","peony","tall_grass"])
        b.set(sp,x,y0,z); b.set(sp,x,y0+1,z)
    def scarecrow(x,z,y0=0):
        b.col("oak_log",x,z,y0,y0+2)
        b.set("oak_log:x",x-1,y0+2,z); b.set("oak_log:x",x+1,y0+2,z)
        b.set("red_wool",x,y0+2,z); b.set("hay_block:x",x,y0+3,z)
        b.set("hay_block:x",x-1,y0+2,z) if False else None
    def birdbath(x,z):
        b.col("stone_bricks",x,z,0,2)
        for dx in (-1,0,1):
            for dz in (-1,0,1): b.set("stone_brick_slab" if (dx or dz) else "water",x+dx,3,z+dz)
    if style=="round":
        cx,cz=15,15; r=rng.randint(8,10)
        for x in range(cx-r-1,cx+r+2):
            for z in range(cz-r-1,cz+r+2):
                d=math.hypot(x-cx,z-cz)
                if abs(d-r)<0.6 and not (z>cz+r-1 and abs(x-cx)<=1): b.set(fence,x,0,z)
                elif d<r-1:
                    ring=int(d)
                    if ring==r-2: b.set("dirt_path",x,0,z)
                    elif ring in (2,4):
                        b.set("dirt",x,0,z); b.set(crop(),x,1,z)
                    elif ring==r-3 and (x*7+z)%3==0: b.set(rng.choice(flowers),x,1,z)
        b.set(gate+":front",cx,0,cz+r); b.set(gate+":front",cx+1,0,cz+r)
        birdbath(cx,cz)
        feats+=["a circular fenced garden","concentric crop rings","a front gate","a birdbath with an water surface in the centre"]
        b.mark_at((cx,3,cz),"water")
    elif style=="orchard":
        x0,z0,x1,z1=6,7,25,24
        for x in range(x0,x1+1):
            for z in (z0,z1):
                if not (z==z0 and x in (15,16)): b.set(fence,x,0,z)
        for z in range(z0,z1+1):
            for x in (x0,x1): b.set(fence,x,0,z)
        b.set(gate+":front",15,0,z0); b.set(gate+":front",16,0,z0)
        for x in range(x0+1,x1): b.set("dirt_path",x,0,15)
        for z in range(z0+1,z1): b.set("dirt_path",15,0,z)
        for tx in (9,21):
            for tz in (10,20):
                b.col("oak_log",tx,tz,0,2); _blob(b,rng,tx,4,tz,2,1.5,2,"oak_leaves")
                b.set("oak_log",tx,3,tz)
        for x in range(9,24,2):
            for z in (13,17):
                b.set("dirt",x,0,z); b.set("sweet_berry_bush",x,1,z)
        _disc(b,22,21,2,"water",0); b.set("sand",22,0,19)
        for x in range(x0+1,x1,2): tall_flower(x,z0+1)
        for x in range(10,22): b.set("oak_leaves",x,1,z1-2)
        feats+=["a hedge along the back fence","tall flowers along the front"]
        feats+=["a fenced orchard with small trees","berry bush rows","an water pond","a front gate"]
        b.mark_at((22,0,21),"water")
    elif style=="terraced":
        x0,z0,x1,z1=7,8,24,23
        for x in range(x0,x1+1):
            for z in (z0,z1):
                if not (z==z0 and x in (15,16)): b.set(fence,x,0,z)
        for z in range(z0,z1+1):
            for x in (x0,x1): b.set(fence,x,0,z)
        b.set(gate+":front",15,0,z0); b.set(gate+":front",16,0,z0)
        mid=rng.randint(13,17)
        for x in range(x0+1,x1+1):
            for z in range(z0+1,mid):
                b.set("dirt",x,0,z); b.set("grass_block",x,0,z)
                if z==mid-1: b.set("stone_bricks",x,0,z)
            for z in range(mid,z1):
                b.set("dirt",x,0,z); b.set("dirt",x,1,z); b.set("grass_block",x,1,z)
        for x in (15,16):
            b.set("stone_brick_slab",x,0,mid); b.set("stone_bricks",x,1,mid-1)
        for x in range(x0+2,x1-1):
            for z in (z0+3,z0+5,z0+8):
                if z<mid-1: b.set("dirt",x,0,z); b.set(crop(),x,1,z)
            for z in (mid+2,mid+4,z1-3):
                if z<z1-1: b.set("dirt",x,1,z); b.set(crop(),x,2,z)
        for x in range(x0+1,x1,2): tall_flower(x,mid-2,1)
        for x in range(x0+3,x1-3): b.set("oak_leaves",x,2,z1-2)
        feats.append("a hedge along the upper terrace")
        birdbath(15,z0+4)
        feats+=["a two-level terraced garden","a front gate","a birdbath with an water surface"]
        b.mark_at((15,3,z0+4),"water")
    elif style=="long_beds":
        x0,z0,x1,z1=rng.choice([(5,9,26,22),(7,8,24,23),(6,10,25,21)])
        for x in range(x0,x1+1):
            for z in (z0,z1):
                if not (z==z0 and x in (15,16)): b.set(fence,x,0,z)
        for z in range(z0,z1+1):
            for x in (x0,x1): b.set(fence,x,0,z)
        b.set(gate+":front",15,0,z0); b.set(gate+":front",16,0,z0)
        nbed=rng.randint(2,4); vert=rng.random()<0.4
        if vert:
            bedxs=[x0+3+int(k*(x1-x0-6)/max(1,nbed-1)) if nbed>1 else (x0+x1)//2 for k in range(nbed)]
            for bx in bedxs:
                for z in range(z0+2,z1-1):
                    b.set("oak_slab",bx-1,0,z); b.set("oak_slab",bx+1,0,z)
                    b.set("dirt",bx,0,z); b.set(crop(),bx,1,z)
            if nbed>=2:
                chx=(bedxs[0]+bedxs[1])//2
                for z in range(z0+2,z1-1): b.set("water",chx,0,z)
                feats.append("water irrigation channels between the beds")
            for bx in bedxs: scarecrow(bx,z1-2)
            feats.append("scarecrows at the bed ends")
        else:
            bedzs=[z0+3+int(k*(z1-z0-6)/max(1,nbed-1)) if nbed>1 else (z0+z1)//2 for k in range(nbed)]
            for bz in bedzs:
                for x in range(x0+2,x1-1):
                    b.set("oak_slab",x,0,bz-1); b.set("oak_slab",x,0,bz+1)
                    b.set("dirt",x,0,bz); b.set(crop(),x,1,bz)
            if nbed>=2:
                chz=(bedzs[0]+bedzs[1])//2
                for x in range(x0+2,x1-1): b.set("water",x,0,chz)
                feats.append("water irrigation channels between the beds")
            for bz in bedzs: scarecrow(x0+1,bz)
            feats.append("scarecrows at the bed ends")
        birdbath(x1-2,z1-2)
        feats+=["long bordered crop beds","a front gate","a birdbath with an water surface"]
        b.mark_at((x1-2,3,z1-2),"water")
    else:
        x0,z0=rng.randint(5,8),rng.randint(6,9); x1,z1=x0+rng.randint(15,19),z0+rng.randint(12,16)
        x1=min(x1,26); z1=min(z1,24)
        for x in range(x0,x1+1):
            for z in (z0,z1):
                if not (z==z0 and x in (15,16)): b.set(fence,x,0,z)
        for z in range(z0,z1+1):
            for x in (x0,x1): b.set(fence,x,0,z)
        b.set(gate+":front",15,0,z0); b.set(gate+":front",16,0,z0)
        mz=(z0+z1)//2
        for x in range(x0+1,x1):
            if x%2==0: b.set("dirt_path",x,0,mz)
        for z in range(z0+1,z1):
            if z%2==0: b.set("dirt_path",15,0,z)
        for x in range(x0+2,x1-1):
            for z in (z0+3,z1-3):
                b.set("dirt",x,0,z); b.set(crop(),x,1,z)
            for z in (z0+2,z1-2):
                if x%2==0: b.set("dirt",x,0,z); b.set(crop(),x,1,z)
        for x in range(x0+1,x1):
            if x%2==0: tall_flower(x,z1-1)
            else: b.set(rng.choice(flowers),x,1,z1-1)
            if x%3==0: tall_flower(x,z0+1)
        for x in range(x0+3,x1-3): b.set("oak_leaves",x,1,z1-2)
        scarecrow(x0+3,mz+1)
        feats.append("a scarecrow among the crops"); feats.append("a hedge row along the back")
        use_pool=rng.random()<0.4
        if use_pool:
            _disc(b,15,mz,2,"water",0); feats.append("a central water pool")
            b.mark_at((15,0,mz),"water")
        else:
            birdbath(15,mz); feats.append("a birdbath with an water surface in the centre")
            b.mark_at((15,3,mz),"water")
        for x,z in [(x0+1,z0+1),(x1-1,z0+1),(x0+1,z1-1),(x1-1,z1-1)]: _blob(b,rng,x,1,z,1,1,1,"oak_leaves")
        b.set("beehive:front",x1-2,0,z1-3)
        feats+=["a fenced garden plot","crop rows and flower borders","a front gate","leaf shrubs in the corners","a beehive"]
    return b,_spec(b,"garden",style.replace("_"," ")+" garden",feats,{"crop":crops,"layout":style}),None

# ---------- scene ----------
def gen_scene(rng):
    b=B(); tmpl=rng.choice(["village_green","riverside","hill_shrine","market_lane","forest_camp"])
    feats=[]
    if tmpl=="village_green":
        for x in range(5,28):
            for z in range(13,18): b.set("cobblestone" if z!=15 else "dirt_path",x,0,z)
        # well left
        wx,wz=9,20
        _disc(b,wx,wz,2,"stone_bricks",0,rng=rng); _disc(b,wx,wz,2,"stone_bricks",1,rng=rng); b.set("water",wx,0,wz)
        for sx in (wx-2,wx+2): b.col("oak_log",sx,wz,0,4)
        for x in range(wx-3,wx+4): b.set("spruce_planks",x,5,wz-1); b.set("spruce_planks",x,5,wz+1); b.set("spruce_planks",x,6,wz)
        feats+=["a cobbled village-green path","a stone well"]
        _disc(b,15,15,3,"cobblestone",0)
        for x in range(9,17): b.set("oak_fence",x,0,8)
        for (bx,bz) in [(6,20),(24,12),(12,22)]: _blob(b,rng,bx,1,bz,1,1,1,"oak_leaves")
        for dx in (-1,0,1): b.set("oak_log:x",13+dx,1,17)
        for fx in (7,18,26): b.set(rng.choice(["poppy","dandelion","red_tulip"]),fx,1,13)
        feats.append("benches, shrubs and a fence run around the green")
        for z in range(16,20): b.set("dirt_path",9,0,z)
        for z in range(16,19): b.set("dirt_path",23,0,z)
        for (tx,tz) in [(23,10),(8,9)]:
            for dx in (-1,0,1):
                for dz in (-1,0,1):
                    if (dx or dz) and (tx+dx,0,tz+dz) not in b.b: b.set("dirt_path",tx+dx,0,tz+dz)
        for fx,fz in [(12,20),(20,11),(26,21)]:
            b.set("sunflower",fx,1,fz); b.set("sunflower",fx,2,fz)
        feats.append("dirt spurs linking the well, stall and trees to the green")
        tree_at(b,rng,23,10,"oak"); tree_at(b,rng,8,9,"birch"); feats+=["oak and birch trees"]
        lamp_at(b,rng,20,20,"lantern"); lamp_at(b,rng,20,10,"hanging"); feats.append("lantern posts")
        # mini stall right
        for x in (22,24):
            for z in (19,21): b.col("oak_log",x,z,0,3)
        b.fill("oak_planks",22,1,19,24,2,19)
        for x in range(21,26): b.set("red_wool" if x%2 else "white_wool",x,4,20)
        b.set("melon",23,3,19); feats.append("a small striped market stall")
    elif tmpl=="riverside":
        for x in range(12,20):
            for z in range(3,29): b.set("water",x,0,z)
        for x in range(5,27):
            y=3
            for z in (14,15,16): b.set("oak_planks",x,y,z)
            b.set("oak_fence",x,y+1,14); b.set("oak_fence",x,y+1,16)
        for x in (7,24):
            for z in (14,16): b.col("oak_log",x,z,0,2)
        feats+=["a water river","a plank bridge with railings"]
        for x in (11,20):
            for z in range(8,24): b.set("sand",x,0,z)
        for zz in range(9,24,3): b.col("sugar_cane",11,zz,1,2); b.col("sugar_cane",20,zz+1,1,2)
        _blob(b,rng,14,0,21,1,1,1,"stone"); _blob(b,rng,18,0,9,1,1,1,"cobblestone")
        for x in range(4,11): b.set("gravel",x,0,15)
        for x in range(20,28): b.set("gravel",x,0,15)
        feats.append("sandy banks with reeds and approach paths")
        for zz in (14,16):
            for x in range(4,11): b.set("gravel",x,0,zz)
            for x in range(20,28): b.set("gravel",x,0,zz)
        for zz in range(11,14): b.set("dirt_path",7,0,zz)
        for xx in range(7,11): b.set("dirt_path",xx,0,11)
        for zz in range(17,20): b.set("dirt_path",24,0,zz)
        for xx in range(21,25): b.set("dirt_path",xx,0,19)
        feats.append("widened gravel approaches and dirt spurs to the bank trees")
        tree_at(b,rng,7,9,rng.choice(["cherry","birch"])); tree_at(b,rng,24,20,rng.choice(["oak","willow"])); feats+=["trees on both banks"]
        rock_at(b,rng,8,24,2,"stone",1)
        b.col("oak_log",22,10,0,4); b.set("lantern",22,5,10); feats.append("a bank lantern")
    elif tmpl=="hill_shrine":
        for x in range(6,27):
            for z in range(14,25): b.set("stone_bricks",x,0,z)
        # dirt-sided terraced mound (solid layers, grass only on top layer)
        for y in range(4):
            m="grass_block" if y==3 else "dirt"
            b.fill(m,10+y, y, 6+y, 21-y, y, 13-y)
        feats+=["stone steps to a hill shrine","a red gate at the top"]
        # gate posts embedded in mound top (top layer y3 spans z9..10, x13..18 shrink: use y3 rect front row z9)
        for x in (12,19): b.col("crimson_stem",x,9,2,7)
        b.fill("crimson_planks",10,8,9,21,8,9); b.set("crimson_planks",10,7,9); b.set("crimson_planks",21,7,9)
        b.set("lantern:hanging",12,7,9); b.set("lantern:hanging",19,7,9)
        # steps from platform up mound front (z13 face) at centre
        for i in range(3):
            b.set("stone_bricks",15,i+1,14-i); b.set("stone_bricks",16,i+1,14-i)
        for x in (8,23): lamp_at(b,rng,x,14,"lantern")
        tree_at(b,rng,6,6,"spruce"); feats.append("a spruce beside the shrine")
        for sx,sz in [(13,14),(18,14)]:
            b.col("stone_bricks",sx,sz,0,2); b.set("glowstone",sx,3,sz); b.set("stone_brick_slab:top",sx,4,sz)
        for sx in (11,20):
            b.col("crimson_stem",sx,8,4,7); b.set("white_wool",sx,6,8)
        for (bx,bz) in [(9,9),(21,9)]: _blob(b,rng,bx,4,bz,1,1,1,"spruce_leaves")
        feats.append("stone lanterns flanking the steps")
        for zz in range(25,31):
            b.set("dirt_path",15,0,zz); b.set("dirt_path",16,0,zz)
        lamp_at(b,rng,13,27,"lantern"); lamp_at(b,rng,18,27,"lantern")
        for fx,fz in [(8,16),(23,16)]:
            b.set("lilac",fx,1,fz); b.set("lilac",fx,2,fz)
        feats.append("a dirt entrance path with lanterns leading to the shrine platform")
    elif tmpl=="market_lane":
        for i in range(22):
            x,z=5+i,10+i
            for dx in range(3):
                for dz in range(3): b.set("gravel",x+dx,0,z+dz)
        for (sx,sz,col) in [(8,16,"red_wool"),(20+rng.choice([-2,0,2]),12+rng.choice([0,2]),"blue_wool")]:
            for x in (sx,sx+3):
                for z in (sz,sz+2): b.col("spruce_log",x,z,0,3)
            b.fill("oak_planks",sx,1,sz,sx+3,2,sz)
            for x in range(sx-1,sx+5): b.set(col if x%2 else "white_wool",x,4,sz+1)
            b.set("pumpkin",sx+1,3,sz); b.set("cake",sx+2,3,sz)
        feats+=["a diagonal gravel lane","two striped market stalls"]
        b.set("barrel",13,0,14); b.set("barrel",13,0,15); b.set("hay_block:x",17,0,20)
        for px,pz in [(12,20),(22,14)]:
            b.col("dark_oak_log",px,pz,0,3); b.set("red_wool",px,3,pz-1); b.set("white_wool",px,2,pz-1)
        _blob(b,rng,7,1,24,2,1,2,"oak_leaves")
        feats.append("crates, banner poles and a shrub along the lane")
        for (px,pz) in [(9,15),(10,14),(19,14),(21,13)]:
            b.set("dirt_path",px,0,pz); b.set("dirt_path",px+1,0,pz)
        for x in range(6,12): b.set("oak_fence",x,0,20)
        b.set("barrel",18,0,19); b.set("hay_block:x",9,0,19)
        feats.append("dirt spurs from the lane to each stall counter")
        lamp_at(b,rng,14,22,"hanging"); tree_at(b,rng,25,24,"acacia"); feats+=["a hanging lantern and an acacia tree"]
    else:
        tree_at(b,rng,8,9,"birch"); tree_at(b,rng,24,9,"oak"); feats+=["birch and oak trees"]
        _disc(b,16,18,3,"coarse_dirt",0); b.set("campfire",16,1,18)
        for dx,dz in [(2,0),(-2,0),(0,2),(0,-2),(1,1),(-1,-1)]:
            b.set("cobblestone",16+dx,1,18+dz)
        for dx in (-1,0,1): b.set("oak_log:x",16+dx,0,21)
        # profile tent behind fire
        for z in range(14,19):
            b.set("green_wool_stairs:left",10,1,z); b.set("green_wool_stairs:right",14,1,z)
            b.set("green_wool_stairs:left",11,2,z); b.set("green_wool_stairs:right",13,2,z)
            b.set("green_wool",12,3,z)
        b.set("green_wool",10,1,14); b.set("green_wool",14,1,14); b.set("green_wool",11,2,14); b.set("green_wool",13,2,14)
        b.set("black_wool",12,1,15)
        rock_at(b,rng,22,20,2,"granite",1)
        feats+=["a campfire clearing with log seats","a small green shelter","granite rocks"]
        b.col("oak_log",19,21,0,1); b.col("oak_log",13,21,0,1)
        b.set("barrel",20,0,16); b.set("barrel",20,0,17)
        for sx in range(12,21,2): b.set("cobblestone_slab",sx,0,23)
        _blob(b,rng,11,1,12,1,1,1,"oak_leaves")
        feats.append("stump seats, barrels and stepping stones")
        for zz in range(22,29):
            for xx in (15,16): b.set("dirt_path",xx,0,zz)
        b.set("dirt_path",13,0,16); b.set("dirt_path",14,0,17)
        _blob(b,rng,10,1,22,1,1,1,"oak_leaves"); _blob(b,rng,21,1,24,1,1,1,"oak_leaves")
        b.set("peony",20,1,12); b.set("peony",20,2,12)
        feats.append("a dirt path from the clearing to the front edge")
    return b,_spec(b,"scene",tmpl,feats,{"template":tmpl}),None

# ---------- shared roof helpers (round 7 kinds) ----------
def hip_roof(b,x0,z0,x1,z1,y,st,cap):
    """Pyramid/hip roof of `st` stairs over x0..x1, z0..z1 starting at y; returns top y."""
    i=0
    while True:
        a0,a1,c0,c1=x0+i,x1-i,z0+i,z1-i
        if a0>a1 or c0>c1: return y+i-1
        yy=y+i
        if a0==a1 or c0==c1:
            b.fill(cap,a0,yy,c0,a1,yy,c1); return yy
        for x in range(a0,a1+1):
            b.set(st+":front",x,yy,c0); b.set(st+":back",x,yy,c1)
        for z in range(c0+1,c1):
            b.set(st+":left",a0,yy,z); b.set(st+":right",a1,yy,z)
        i+=1

def gable_x(b,x0,x1,z0,z1,y,st,cap,end_mat=None,end_x=()):
    """Gable roof with the ridge along x; stairs rows step up from front and back.
    `end_x` columns get gable-end infill of `end_mat` under the slopes. Returns ridge y."""
    i=0
    while True:
        c0,c1=z0+i,z1-i
        if c0>c1: return y+i-1
        yy=y+i
        if c0==c1:
            b.fill(cap,x0,yy,c0,x1,yy,c0); return yy
        b.fill(st+":front",x0,yy,c0,x1,yy,c0); b.fill(st+":back",x0,yy,c1,x1,yy,c1)
        if end_mat:
            for ex in end_x:
                for z in range(c0+1,c1): b.set(end_mat,ex,yy,z)
        i+=1

def _ring(cx,cz,r):
    """Cells of a 1-thick round ring of radius r."""
    out=[]
    for x in range(cx-r-1,cx+r+2):
        for z in range(cz-r-1,cz+r+2):
            d=math.hypot(x-cx,z-cz)
            if r-0.5<=d<r+0.5: out.append((x,z))
    return out

def _discxz(cx,cz,r):
    return [(x,z) for x in range(cx-r-1,cx+r+2) for z in range(cz-r-1,cz+r+2) if math.hypot(x-cx,z-cz)<r+0.5]

# ---------- windmill ----------
def gen_windmill(rng):
    b=B(); cx,cz=15,15
    style=rng.choice(["stone_tower","timber","tapered"])
    base=rng.choice(["cobblestone","stone_bricks","mossy_cobblestone"])
    wood=rng.choice(["spruce","oak","dark_oak"])
    body={"stone_tower":base,"timber":f"{wood}_planks","tapered":rng.choice(["white_terracotta","white_concrete",f"{wood}_planks"])}[style]
    logm=f"{wood}_log" if wood!="oak" else "stripped_oak_log"
    roofw=rng.choice(["dark_oak","spruce"]) if wood!="dark_oak" else "spruce"
    hw=3; Hb=rng.randint(9,11)
    feats=[]
    b.fill("polished_andesite",cx-hw-1,0,cz-hw-1,cx+hw+1,0,cz+hw+1)  # base course, 1 out for depth
    for y in range(1,Hb+1):
        r=hw if (style!="tapered" or y<=Hb//2+1) else hw-1
        for x in range(cx-r,cx+r+1):
            for z in range(cz-r,cz+r+1):
                if abs(x-cx)<r and abs(z-cz)<r: continue
                corner=abs(x-cx)==r and abs(z-cz)==r
                s=base if y<=3 else body
                if corner and y>3: s=logm
                b.set(s,x,y,z)
        if style=="tapered" and y==Hb//2+2:
            for x in range(cx-hw,cx+hw+1):
                for z in range(cz-hw,cz+hw+1):
                    if max(abs(x-cx),abs(z-cz))==hw: b.set(f"{wood}_slab",x,y,z)  # skirt on the taper ledge
    # floor band at the stone/wood seam
    for x in range(cx-hw,cx+hw+1):
        for z in (cz-hw,cz+hw): b.set(logm+":x",x,4,z)
    for z in range(cz-hw+1,cz+hw): b.set(logm+":z",cx-hw,4,z); b.set(logm+":z",cx+hw,4,z)
    feats.append(f"a {nice(base)} base with a log band above it")
    b.set(f"{wood}_door:front",cx,1,cz-hw); b.set(f"{wood}_door:front",cx,2,cz-hw)
    b.mark_at((cx,1,cz-hw),f"{wood}_door")
    for x in (cx-hw-1,cx+hw+1): b.set("lantern",x,1,cz-hw-1)
    r_top=hw if style!="tapered" else hw-1
    for y in (6,8):
        if y<Hb:
            b.set("glass_pane",cx-r_top,y,cz); b.set("glass_pane",cx+r_top,y,cz); b.set("glass_pane",cx,y,cz+r_top)
    feats.append("small glass windows")
    top=hip_roof(b,cx-r_top-1,cz-r_top-1,cx+r_top+1,cz+r_top+1,Hb+1,f"{roofw}_stairs",f"{roofw}_planks")
    feats.append(f"a pyramid roof of {nice(roofw)} stairs with an overhang")
    # sails on the front face
    hy=Hb-1; zh=cz-r_top-1; zs=zh-1
    b.set(logm+":z",cx,hy,zh)
    L=rng.choice([6,7]) if hy-7>=1 else 6
    L=min(L,hy-1)
    sail=rng.choice(["white_wool","white_wool","light_gray_wool","red_wool"])
    arm="stripped_spruce_log" if wood!="spruce" else "stripped_dark_oak_log"
    for k in range(0,L+1):
        b.set(arm+":x",cx+k,hy,zs); b.set(arm+":x",cx-k,hy,zs)
        b.set(arm,cx,hy+k,zs); b.set(arm,cx,hy-k,zs)
    for k in range(2,L+1):
        for t in (1,2):
            b.set(sail,cx+k,hy-t,zs); b.set(sail,cx-k,hy+t,zs)
            b.set(sail,cx+t,hy+k,zs); b.set(sail,cx-t,hy-k,zs)
    b.mark_at((cx+L,hy,zs),arm)
    feats.append(f"four {nice(sail)} sails on the front")
    if rng.random()<0.5:
        b.fill("hay_block",cx+hw+2,0,cz-1,cx+hw+2,0,cz+1); b.set("hay_block",cx+hw+2,1,cz)
        feats.append("hay bales stacked at the side")
    return b,_spec(b,"windmill",style.replace("_"," ")+" windmill",feats,{"sail":sail,"wood":wood,"base_material":base}),None

# ---------- lighthouse ----------
def gen_lighthouse(rng):
    b=B(); cx,cz=15,15
    style=rng.choice(["red_white","black_white","stone","blue_white"])
    colA,colB={"red_white":("white_concrete","red_concrete"),"black_white":("white_concrete","black_concrete"),
               "stone":("stone_bricks","polished_andesite"),"blue_white":("white_concrete","blue_concrete")}[style]
    rockm=rng.choice(["stone","andesite","cobblestone"])
    feats=[]
    for (x,z) in _discxz(cx,cz,9): b.set("water",x,0,z)
    _blob(b,rng,cx,0,cz,6,2.2,6,rockm); _blob(b,rng,cx+3,0,cz-2,3,1.6,3,"mossy_cobblestone")
    b.fill("polished_andesite",cx-1,0,cz-8,cx+1,0,cz-5)  # landing
    feats.append(f"a rocky {nice(rockm)} island in water")
    y0=3; Ht=rng.randint(14,17); band=rng.choice([2,3])
    for y in range(y0,y0+Ht):
        r=3 if y<y0+Ht//2 else 2
        s=colA if ((y-y0)//band)%2==0 else colB
        for (x,z) in _ring(cx,cz,r): b.set(s,x,y,z)
    for (x,z) in _discxz(cx,cz,3): b.set("polished_andesite",x,y0-1,z)
    b.set("oak_door:front",cx,y0,cz-3); b.set("oak_door:front",cx,y0+1,cz-3)
    b.mark_at((cx,y0,cz-3),"oak_door")
    b.fill("stone_brick_stairs:front",cx-1,y0-1,cz-4,cx+1,y0-1,cz-4)
    for y in range(y0+4,y0+Ht-2,4):
        r=3 if y<y0+Ht//2 else 2
        b.set("glass_pane",cx,y,cz-r)
    feats.append(f"a round tower striped {nice(colA)} and {nice(colB)}" if colA!=colB and style!="stone" else "a round stone brick tower")
    gy=y0+Ht
    for (x,z) in _discxz(cx,cz,3): b.set("polished_andesite",x,gy,z)
    for (x,z) in _ring(cx,cz,3): b.set("iron_bars",x,gy+1,z)
    feats.append("a gallery with an iron railing")
    for (x,z) in _ring(cx,cz,1):
        b.set("glass",x,gy+1,z); b.set("glass",x,gy+2,z)
    light=rng.choice(["sea_lantern","glowstone","redstone_lamp"])
    b.set(light,cx,gy+1,cz); b.set(light,cx,gy+2,cz)
    capm=colB if style!="stone" else "dark_oak_planks"
    for (x,z) in _discxz(cx,cz,2): b.set(capm,x,gy+3,z)
    b.set(capm,cx,gy+4,cz); b.set("lightning_rod",cx,gy+5,cz)
    b.mark_at((cx,gy+1,cz),light)
    feats.append(f"a glass lantern room with a {nice(light)} light")
    if rng.random()<0.45:
        hx0,hz0=cx+3,cz-6
        b.fill("stone_bricks",hx0,1,hz0,hx0+4,3,hz0+3); b.fill(None,hx0+1,1,hz0+1,hx0+3,3,hz0+2)
        b.set("spruce_door:front",hx0+2,1,hz0); b.set("spruce_door:front",hx0+2,2,hz0)
        b.set("glass_pane",hx0+4,2,hz0+1)
        gable_x(b,hx0-1,hx0+5,hz0-1,hz0+4,4,"spruce_stairs","spruce_slab","spruce_planks",(hx0,hx0+4))
        feats.append("a small keeper's hut")
    return b,_spec(b,"lighthouse",style.replace("_"," and ")+" lighthouse" if style!="stone" else "stone lighthouse",feats,{"light":light,"stripe":[colA,colB]}),None

# ---------- gazebo ----------
def gen_gazebo(rng):
    b=B(); cx,cz=15,15
    style=rng.choice(["wooden","stone","cherry","garden"])
    wood={"wooden":rng.choice(["oak","spruce","dark_oak"]),"stone":"spruce","cherry":"cherry","garden":"birch"}[style]
    floor_m={"wooden":f"{wood}_planks","stone":"smooth_stone","cherry":"cherry_planks","garden":"birch_planks"}[style]
    post={"wooden":f"{wood}_log","stone":"quartz_pillar","cherry":"stripped_cherry_log","garden":"birch_fence"}[style]
    rail={"stone":"stone_brick_wall"}.get(style,f"{wood}_fence")
    roofm={"wooden":"dark_oak" if wood!="dark_oak" else "spruce","stone":"stone_brick","cherry":"cherry","garden":"spruce"}[style]
    basem="stone_bricks" if style!="cherry" else "mud_bricks"
    s=rng.choice([3,4]); x0,x1,z0,z1=cx-s,cx+s,cz-s,cz+s
    b.fill(basem,x0,0,z0,x1,0,z1); b.fill(floor_m,x0,1,z0,x1,1,z1)
    b.fill(f"{'stone_brick' if basem=='stone_bricks' else 'mud_brick'}_stairs:front",cx-1,0,z0-1,cx+1,0,z0-1)
    feats=[f"a raised {nice(floor_m)} floor with front steps"]
    H=4
    posts=[(x0,z0),(x1,z0),(x0,z1),(x1,z1)]
    if s==4: posts+=[(cx,z1),(x0,cz),(x1,cz)]
    for (x,z) in posts: b.col(post,x,z,2,1+H)
    for x in range(x0,x1+1):
        for z in (z0,z1):
            if (x,z) in posts: continue
            if z==z0 and abs(x-cx)<=1: continue
            b.set(rail,x,2,z)
    for z in range(z0+1,z1):
        for x in (x0,x1):
            if (x,z) not in posts: b.set(rail,x,2,z)
    feats.append(f"{nice(post)} posts with {nice(rail)} railings")
    yb=2+H
    beam=f"{roofm}_slab:top"
    for x in range(x0,x1+1):
        for z in (z0,z1):
            if (x,z) not in posts: b.set(beam,x,yb-1,z)
    for z in range(z0+1,z1):
        for x in (x0,x1):
            if (x,z) not in posts: b.set(beam,x,yb-1,z)
    top=hip_roof(b,x0-1,z0-1,x1+1,z1+1,yb,f"{roofm}_stairs",f"{roofm}_slab")
    feats.append(f"a pyramid roof of {nice(roofm)} stairs with an overhang")
    # hanging lantern on a chain from the apex
    b.col("iron_chain",cx,cz,yb,top-1)
    b.set("lantern:hanging",cx,yb-1,cz) if yb-1>2 else None
    b.mark_at((cx,yb-1,cz),"lantern") if yb-1>2 else None
    feats.append("a lantern hanging in the middle")
    bench=f"{wood}_stairs"
    for x in range(cx-1,cx+2): b.set(bench+":back",x,2,z1-1)
    feats.append("a bench along the back")
    if style in ("garden","cherry"):
        for (x,z) in [(x0-1,z0+1),(x1+1,z0+1),(x0-1,z1-1),(x1+1,z1-1)]:
            b.set("grass_block",x,0,z); b.set(rng.choice(["rose_bush","peony","lilac","azalea"]) ,x,1,z)
        feats.append("flower bushes around the base")
    return b,_spec(b,"gazebo",style+" gazebo",feats,{"wood":wood,"roof":roofm}),None

# ---------- gatehouse ----------
def gen_gatehouse(rng):
    b=B(); cx,cz=15,15
    mat=rng.choice(["stone_bricks","cobblestone","deepslate_bricks","sandstone"])
    trim={"stone_bricks":"polished_andesite","cobblestone":"stone_bricks","deepslate_bricks":"polished_deepslate","sandstone":"cut_sandstone"}[mat]
    stair={"stone_bricks":"stone_brick_stairs","cobblestone":"cobblestone_stairs","deepslate_bricks":"deepslate_brick_stairs","sandstone":"sandstone_stairs"}[mat]
    style=rng.choice(["crenellated","roofed","bannered"])
    feats=[]
    Ht=rng.randint(11,13); Hg=rng.randint(8,9); Hw=rng.randint(6,7); ext=rng.choice([3,4,5])
    def tower(xa):
        for y in range(0,Ht):
            for x in range(xa,xa+5):
                for z in range(cz-2,cz+3):
                    if xa<x<xa+4 and cz-2<z<cz+2 and y>0: continue
                    corner=(x in (xa,xa+4)) and (z in (cz-2,cz+2))
                    b.set(trim if (corner or y==0) else mat,x,y,z)
        for y in (4,7):
            b.set("iron_bars",xa+2,y,cz-2); b.set("iron_bars",xa+2,y+1,cz-2)
    tower(cx-7); tower(cx+3)
    feats.append(f"two square {nice(mat)} towers")
    # gate block between the towers with an arched passage
    for y in range(0,Hg):
        for x in range(cx-2,cx+3):
            for z in range(cz-2,cz+3):
                if abs(x-cx)<=1 and y<=4: continue  # passage 3 wide, 5 tall (y0 floor gap)
                if cz-2<z<cz+2 and y>5 and abs(x-cx)<=1: continue
                b.set(mat,x,y,z)
    for z in (cz-2,cz+2):
        b.set(stair+":right:top",cx-1,4,z); b.set(stair+":left:top",cx+1,4,z)
    b.fill("gravel",cx-1,0,cz-3,cx+1,0,cz+3); b.fill("gravel",cx-1,0,cz-6,cx+1,0,cz-4)
    for x in range(cx-1,cx+2): b.set("iron_bars",x,4,cz); b.set("iron_bars",x,3,cz)
    # protruding arch frame on the front face (depth, and makes the gate read from the front)
    for y in range(0,6):
        b.set(trim,cx-2,y,cz-3); b.set(trim,cx+2,y,cz-3)
    b.fill(trim,cx-2,6,cz-3,cx+2,6,cz-3)
    b.set(stair+":right:top",cx-1,5,cz-3); b.set(stair+":left:top",cx+1,5,cz-3)
    b.mark_at((cx,4,cz),"iron_bars")
    feats.append("an arched gateway with a raised iron portcullis")
    # curtain walls out to the sides
    for side in (-1,1):
        xs=range(cx-8,cx-8-ext,-1) if side<0 else range(cx+8,cx+8+ext)
        for x in xs:
            for z in (cz-1,cz,cz+1):
                for y in range(0,Hw): b.set(mat if y>0 else trim,x,y,z)
            if (x%2)==0: b.set(mat,x,Hw,cz-1)
            b.set(mat,x,Hw,cz+1)
    feats.append("curtain walls running out to both sides")
    def crenel(x0,x1,z0,z1,y):
        for x in range(x0,x1+1):
            for z in range(z0,z1+1):
                if (x in (x0,x1) or z in (z0,z1)) and (x+z)%2==0: b.set(mat,x,y,z)
    if style=="roofed":
        rw=rng.choice(["dark_oak","spruce"])
        for xa in (cx-7,cx+3): hip_roof(b,xa-1,cz-3,xa+5,cz+3,Ht,f"{rw}_stairs",f"{rw}_planks")
        crenel(cx-2,cx+2,cz-2,cz+2,Hg)
        feats.append(f"pyramid {nice(rw)} roofs on the towers")
    else:
        for xa in (cx-7,cx+3):
            b.fill(trim,xa-1,Ht,cz-3,xa+5,Ht,cz+3); crenel(xa-1,xa+5,cz-3,cz+3,Ht+1)
        crenel(cx-2,cx+2,cz-2,cz+2,Hg)
        feats.append("crenellated tops with an overhanging parapet")
    if style=="bannered":
        col=rng.choice(["red_wool","blue_wool","yellow_wool","green_wool"])
        for y in range(Hg-3,Hg): b.set(col,cx,y,cz-3)
        for xa in (cx-7,cx+3):
            for y in range(Ht-4,Ht-1): b.set(col,xa+2,y,cz-3)
        b.mark_at((cx,Hg-1,cz-3),col.split(":")[0])
        feats.append(f"{nice(col)} banners on the front")
    for x in (cx-3,cx+3): b.set("lantern",x,1,cz-3); b.set(trim,x,0,cz-3)
    return b,_spec(b,"gatehouse",style+" gatehouse",feats,{"material":mat}),None

# ---------- greenhouse ----------
def gen_greenhouse(rng):
    b=B(); cx,cz=15,15
    frame=rng.choice(["stripped_oak_log","dark_oak_log","white_concrete","stripped_spruce_log"])
    fst={"stripped_oak_log":"oak_stairs","dark_oak_log":"dark_oak_stairs","white_concrete":"quartz_stairs","stripped_spruce_log":"spruce_stairs"}[frame]
    basem=rng.choice(["stone_bricks","bricks","cobblestone","mossy_stone_bricks"])
    glass=rng.choice(["glass","glass","light_blue_stained_glass","white_stained_glass"])
    L=rng.choice([11,13,15]); Wd=rng.choice([7,9])
    x0=cx-L//2; x1=x0+L-1; z0=cz-Wd//2; z1=z0+Wd-1
    Hw=3
    b.fill(basem,x0,0,z0,x1,1,z1); b.fill(None,x0+1,1,z0+1,x1-1,1,z1-1)
    feats=[f"a low {nice(basem)} base"]
    posts=[x for x in range(x0,x1+1) if (x-x0)%3==0 or x==x1]
    for y in range(2,2+Hw):
        for x in range(x0,x1+1):
            for z in (z0,z1): b.set(frame if x in posts or y==1+Hw else glass,x,y,z)
        for z in range(z0+1,z1):
            for x in (x0,x1): b.set(frame if (z-z0)%3==0 or y==1+Hw else glass,x,y,z)
    feats.append(f"{nice(glass)} walls in a {nice(frame)} frame")
    yr=2+Hw
    i=0
    while True:
        c0,c1=z0+i,z1-i
        if c0>c1: break
        yy=yr+i
        for x in range(x0,x1+1):
            if c0==c1: b.set(frame+":x" if frame.endswith("_log") else frame,x,yy,c0); continue
            if x in posts: b.set(fst+":front",x,yy,c0); b.set(fst+":back",x,yy,c1)
            else: b.set(glass,x,yy,c0); b.set(glass,x,yy,c1)
        for x in (x0,x1):
            for z in range(c0+1,c1): b.set(glass,x,yy,z)
        if c0==c1: break
        i+=1
    feats.append("a glass gable roof with framed rafters")
    # interior beds, path and trough
    b.fill("gravel" if rng.random()<0.5 else "bricks",x0+1,1,cz,x1-1,1,cz)
    crops=rng.sample(["wheat","carrots","potatoes","beetroots"],2)
    for z,crop in ((z0+1,crops[0]),(z1-1,crops[1])):
        for x in range(x0+1,x1):
            b.set("farmland",x,1,z); b.set(crop,x,2,z)
    if Wd==9:
        for x in range(x0+1,x1):
            for z in (z0+2,z1-2):
                if (x-x0)%4==2: b.set("water",x,1,z)
                else: b.set("grass_block",x,1,z); b.set(rng.choice(["poppy","dandelion","blue_orchid","allium","oxeye_daisy","cornflower"]),x,2,z)
        feats.append("flower beds and small water pools")
    else:
        b.set("water",x0+1,1,cz)
        feats.append("a small water trough")
    feats.append(f"rows of {crops[0]} and {crops[1]}")
    b.set("oak_door:front",cx,2,z0); b.set("oak_door:front",cx,3,z0)
    step={"stone_bricks":"stone_brick_stairs","bricks":"brick_stairs","cobblestone":"cobblestone_stairs","mossy_stone_bricks":"mossy_stone_brick_stairs"}[basem]
    b.fill("gravel",cx,0,z0-2,cx,0,z0-1); b.set(step+":front",cx,1,z0-1)
    b.mark_at((cx,2,z0),"oak_door")
    return b,_spec(b,"greenhouse","glass greenhouse",feats,{"frame":frame,"crops":crops}),None

# ---------- sailing ship ----------
def gen_ship(rng):
    b=B(); cz=15
    wood=rng.choice(["dark_oak","spruce","oak"])
    plank=f"{wood}_planks"; trim=rng.choice(["stripped_dark_oak_log","spruce_log","dark_oak_log"]) if wood!="oak" else "spruce_log"
    sail=rng.choice(["white_wool","white_wool","light_gray_wool","red_wool","black_wool"])
    style=rng.choice(["galleon","brig","merchant"])
    HL=rng.choice([20,22,24]); xb=4+3  # bow at low x (after bowsprit room)
    xs=xb; xe=xb+HL-1
    for x in range(1,31):
        for z in range(6,25): b.set("water",x,0,z)
    feats=["a long wooden hull on water"]
    def width(i):
        if i==0: return 1
        if i==1: return 3
        if i<4: return 5
        if i>HL-3: return 5
        return 7
    for i,x in enumerate(range(xs,xe+1)):
        w=width(i); zl=cz-w//2; zr=cz+w//2
        b.fill(trim,x,0,max(zl+1,cz-1),x,0,min(zr-1,cz+1)) if w>=3 else b.set(trim,x,0,cz)
        for y in (1,2):
            for z in range(zl,zr+1):
                edge=z in (zl,zr)
                if edge or y==2: b.set(plank if not (edge and y==1) else trim,x,y,z)
        if w>=3:
            for z in (zl,zr): b.set(f"{wood}_fence",x,3,z)
    # bow rail closes, bowsprit
    b.fill(trim+":x",xs-3,3,cz,xs,3,cz); b.set(f"{wood}_fence",xs-3,4,cz)
    feats.append("a bowsprit at the bow")
    # stern castle
    sc=5 if HL>=22 else 4
    for x in range(xe-sc+1,xe+1):
        for z in range(cz-3,cz+4):
            edge=z in (cz-3,cz+3) or x==xe or x==xe-sc+1
            for y in (3,4):
                if edge: b.set(plank,x,y,z)
            b.set(plank,x,5,z)
            if z in (cz-3,cz+3) or x==xe: b.set(f"{wood}_fence",x,6,z)
    b.set(f"{wood}_door:left",xe-sc+1,3,cz); b.set(f"{wood}_door:left",xe-sc+1,4,cz)
    for z in (cz-3,cz+3): b.set("glass_pane",xe-2,4,z)
    b.mark_at((xe-sc+1,3,cz),f"{wood}_door")
    b.set("lantern",xe,7,cz)
    feats.append("a raised stern cabin with windows")
    nm=2 if style!="merchant" else 1
    masts=[xs+HL*2//5] if nm==1 else [xs+HL//3,xs+HL*3//5]
    for mi,mx in enumerate(masts):
        H=rng.randint(11,13) if mi==len(masts)-1 or nm==1 else rng.randint(10,12)
        b.col(trim,mx,cz,3,3+H)
        for (ylo,yhi,half) in ((5,8,3),(10,2+H,2)):
            yhi=min(yhi,2+H)
            b.fill(trim+":z",mx,yhi+1,cz-half-1,mx,yhi+1,cz+half+1)  # yard
            for y in range(ylo,yhi+1):
                for z in range(cz-half,cz+half+1): b.set(sail,mx+1,y,z)
        flag=rng.choice(["red_wool","blue_wool","yellow_wool"])
        b.set(flag,mx,4+H,cz); b.set(flag,mx-1,4+H,cz)
        b.mark_at((mx,4+H,cz),flag)
    feats.append(f"{'two masts' if nm==2 else 'one mast'} with square {nice(sail)} sails")
    if style=="galleon":
        for x in range(xs+5,xe-sc,3): b.set("polished_basalt:z",x,2,cz-3)
        feats.append("cannon ports along the side")
    if style=="merchant":
        b.set("barrel",xs+HL//2+2,3,cz-1); b.set("barrel",xs+HL//2+2,3,cz+1); b.set("chest:front",xs+HL//2+3,3,cz)
        feats.append("barrels and a chest on deck")
    return b,_spec(b,"ship",f"{style} sailing ship",feats,{"wood":wood,"sail":sail,"masts":nm}),None

_BUILD={"wall":gen_wall,"tree":gen_tree,"path":gen_path,"bridge":gen_bridge,"rock":gen_rock,"hill":gen_hill,
 "stall":gen_stall,"statue":gen_statue,"well":gen_well,"fountain":gen_fountain,"lamp":gen_lamp,"tower":gen_tower,
 "ruin":gen_ruin,"dock":gen_dock,"boat":gen_boat,"campfire":gen_campfire,"garden":gen_garden,"scene":gen_scene,
 "windmill":gen_windmill,"lighthouse":gen_lighthouse,"gazebo":gen_gazebo,"gatehouse":gen_gatehouse,"greenhouse":gen_greenhouse,"ship":gen_ship}

def generate(seed):
    if seed>=900000: raise ValueError("seed reserved")
    if seed<0: seed=seed%900000
    kind=KINDS[seed % len(KINDS)]
    rng=random.Random(seed*2654435761 % (2**32)); rng._occ=seed//len(KINDS)
    b,spec,_=_BUILD[kind](rng)
    b.b=_prune(b.b)
    # drop markers pointing at pruned/mismatched blocks
    spec["markers"]={k:v for k,v in b.mark.items() if tuple(int(t) for t in k.split(",")) in b.b and _base(b.b[tuple(int(t) for t in k.split(","))])==v}
    spec["materials"]=sorted({_base(s) for s in b.b.values()}); spec["size"]=_bbox(b.b); spec["block_count"]=len(b.b)
    spec["descriptions"]=_descs(kind,spec["style"],spec["features"],spec["materials"],spec["size"])
    return dict(b.b),spec

def canonical_hash(blocks):
    if not blocks: return ""
    mx=min(p[0] for p in blocks); my=min(p[1] for p in blocks); mz=min(p[2] for p in blocks)
    items=sorted(((x-mx,y-my,z-mz),s) for (x,y,z),s in blocks.items())
    return hashlib.sha256(repr(items).encode()).hexdigest()



