/* ---- virtual camera: synthetic grain image -> grayscale -> Otsu -> 16 features ---- */
const CVS = (() => {
  const GRAIN = {               // silhouette parameters per variety: half axes in px (camera scale), hilum dent, base colour
    BARBUNYA:{a:186,b:126,dent:.16,w:.7,wob:.06,rgb:[196,150,138],spk:true},
    BOMBAY:  {a:292,b:186,dent:.07,w:.6, rgb:[236,230,214]},
    CALI:    {a:206,b:124,dent:.10,w:.55,rgb:[238,232,218]},
    DERMASON:{a:123,b:83, dent:.06,w:.6, rgb:[240,236,224]},
    HOROZ:   {a:188,b:92, dent:.12,w:.5, rgb:[236,228,206]},
    SEKER:   {a:124,b:100,dent:.03,w:.6, rgb:[242,238,228]},
    SIRA:    {a:150,b:95, dent:.07,w:.55,rgb:[238,232,216]},
  };
  function rng(seed){ let s=seed>>>0||1; return ()=>((s=(s*1664525+1013904223)>>>0)/4294967296); }
  function radius(g,t){
    const e=(g.a*g.b)/Math.sqrt(Math.pow(g.b*Math.cos(t),2)+Math.pow(g.a*Math.sin(t),2));
    let d=t-1.5*Math.PI; d=Math.atan2(Math.sin(d),Math.cos(d));
    return e*(1-g.dent*Math.exp(-(d*d)/(g.w*g.w)))*(1+(g.wob||0)*(Math.sin(7*t+1)+.6*Math.sin(13*t+2)+.4*Math.sin(23*t)));
  }
  /* RGB image of one grain on the dark tray, lit from above */
  function shoot(cls,rot=.35,seed=7,k=1){
    const g0=GRAIN[cls], g=Object.assign({},g0,{a:g0.a*k,b:g0.b*k}), R=rng(seed), pad=26, W=Math.ceil(2*g.a+2*pad), H=W, cx=W/2, cy=H/2;
    const img=new Uint8ClampedArray(W*H*3);
    const spots=[]; if(g.spk) for(let i=0;i<70;i++) spots.push([(R()*2-1)*g.a,(R()*2-1)*g.b,(6+R()*16)*k]);
    for(let y=0;y<H;y++) for(let x=0;x<W;x++){
      const dx=x+.5-cx, dy=y+.5-cy, u=dx*Math.cos(-rot)-dy*Math.sin(-rot), v=dx*Math.sin(-rot)+dy*Math.cos(-rot);
      const t=Math.atan2(v,u), r=Math.hypot(u,v), rr=radius(g,t), k=(y*W+x)*3;
      const n=(R()-.5)*10;
      if(r<=rr){
        const q=r/rr, shade=.80+.20*Math.cos(q*Math.PI/2)-.10*(u/g.a)*.5-.12*(v/g.b)*.5;
        let c=g.rgb.map(c0=>c0*shade);
        if(g.spk&&q<.86){ for(const [sx,sy,sr] of spots){ if((u-sx)**2+(v-sy)**2<sr*sr){ c=[168,92,90].map(c0=>c0*shade); break; } } }
        img[k]=c[0]+n; img[k+1]=c[1]+n; img[k+2]=c[2]+n;
      } else {
        const sh=r<rr*1.08?.6:1;           // soft shadow ring under the grain
        img[k]=34*sh+n; img[k+1]=33*sh+n; img[k+2]=38*sh+n;
      }
    }
    return {W,H,img};
  }
  const gray = ({W,H,img}) => { const g=new Uint8ClampedArray(W*H); for(let i=0;i<W*H;i++) g[i]=.299*img[3*i]+.587*img[3*i+1]+.114*img[3*i+2]; return g; };
  function hist(g){ const h=new Array(256).fill(0); for(const v of g) h[v]++; return h; }
  function equalize(g){ const h=hist(g), n=g.length, cdf=[]; let s=0; for(let i=0;i<256;i++){ s+=h[i]; cdf[i]=s; }
    const c0=cdf.find(v=>v>0), out=new Uint8ClampedArray(n); for(let i=0;i<n;i++) out[i]=Math.round((cdf[g[i]]-c0)/(n-c0)*255); return out; }
  function otsu(h){ const n=h.reduce((a,b)=>a+b,0); let sum=0; for(let i=0;i<256;i++) sum+=i*h[i];
    let sB=0,wB=0,best=0,t=0; for(let i=0;i<256;i++){ wB+=h[i]; if(!wB) continue; const wF=n-wB; if(!wF) break; sB+=i*h[i];
      const mB=sB/wB, mF=(sum-sB)/wF, v=wB*wF*(mB-mF)*(mB-mF); if(v>best){best=v;t=i;} } return t; }
  /* Moore-neighbour boundary trace (8-connected), as MATLAB bwboundaries */
  function trace(m,W,H){
    let s=-1; for(let i=0;i<W*H;i++) if(m[i]){ s=i; break; }
    const dx=[1,1,0,-1,-1,-1,0,1], dy=[0,1,1,1,0,-1,-1,-1], pts=[];
    let x=s%W, y=(s/W)|0, d=7; const x0=x,y0=y;
    do{ pts.push([x,y]); let found=false;
      for(let k=0;k<8;k++){ const nd=(d+6+k)%8, nx=x+dx[nd], ny=y+dy[nd];
        if(nx>=0&&ny>=0&&nx<W&&ny<H&&m[ny*W+nx]){ x=nx; y=ny; d=nd; found=true; break; } }
      if(!found) break;
    } while(!(x===x0&&y===y0) && pts.length<W*H);
    return pts;
  }
  function hull(P){ P=P.slice().sort((a,b)=>a[0]-b[0]||a[1]-b[1]); const cr=(o,a,b)=>(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]);
    const lo=[],up=[]; for(const p of P){ while(lo.length>1&&cr(lo[lo.length-2],lo[lo.length-1],p)<=0) lo.pop(); lo.push(p); }
    for(let i=P.length-1;i>=0;i--){ const p=P[i]; while(up.length>1&&cr(up[up.length-2],up[up.length-1],p)<=0) up.pop(); up.push(p); }
    up.pop(); lo.pop(); return lo.concat(up); }
  function measure(m,W,H){
    let A=0,sx=0,sy=0,x0=W,x1=0,y0=H,y1=0;
    for(let y=0;y<H;y++) for(let x=0;x<W;x++) if(m[y*W+x]){ A++; sx+=x; sy+=y; if(x<x0)x0=x; if(x>x1)x1=x; if(y<y0)y0=y; if(y>y1)y1=y; }
    const mx=sx/A, my=sy/A; let uxx=0,uyy=0,uxy=0;
    for(let y=0;y<H;y++) for(let x=0;x<W;x++) if(m[y*W+x]){ const a=x-mx,b=y-my; uxx+=a*a; uyy+=b*b; uxy+=a*b; }
    uxx=uxx/A+1/12; uyy=uyy/A+1/12; uxy/=A;
    const cm=Math.sqrt((uxx-uyy)**2+4*uxy*uxy);
    const L=2*Math.SQRT2*Math.sqrt(uxx+uyy+cm), l=2*Math.SQRT2*Math.sqrt(uxx+uyy-cm);
    const theta=.5*Math.atan2(2*uxy,uxx-uyy);
    const B=trace(m,W,H), nB=B.length, S=B.map((_,i)=>{ let x=0,y=0; for(let k=-1;k<=1;k++){ const p=B[(i+k+nB)%nB]; x+=p[0]; y+=p[1]; } return [x/3,y/3]; });
    let P=0; for(let i=0;i<nB;i++){ const p=S[i],q=S[(i+1)%nB]; P+=Math.hypot(p[0]-q[0],p[1]-q[1]); }
    const corners=[]; for(const [x,y] of B){ corners.push([x,y],[x+1,y],[x,y+1],[x+1,y+1]); }
    const Hl=hull(corners); let CA=0; for(let i=0;i<Hl.length;i++){ const p=Hl[i],q=Hl[(i+1)%Hl.length]; CA+=p[0]*q[1]-q[0]*p[1]; } CA=Math.abs(CA)/2;
    const Ed=Math.sqrt(4*A/Math.PI), BB=(x1-x0+1)*(y1-y0+1);
    const f={Area:A,Perimeter:P,MajorAxisLength:L,MinorAxisLength:l,AspectRation:L/l,Eccentricity:Math.sqrt(1-(l/L)**2),
      ConvexArea:CA,EquivDiameter:Ed,Extent:A/BB,Solidity:A/CA,roundness:4*Math.PI*A/(P*P),Compactness:Ed/L,
      ShapeFactor1:L/A,ShapeFactor2:A/(L*L*L),ShapeFactor3:A/((L/2)**2*Math.PI),ShapeFactor4:A/((L/2)*(l/2)*Math.PI)};
    return {f,geo:{mx,my,theta,L,l,B,Hl,bbox:[x0,y0,x1,y1]}};
  }
  const FEAT=['Area','Perimeter','MajorAxisLength','MinorAxisLength','AspectRation','Eccentricity','ConvexArea','EquivDiameter','Extent','Solidity','roundness','Compactness','ShapeFactor1','ShapeFactor2','ShapeFactor3','ShapeFactor4'];
  function classify(f,M){ const z=FEAT.map((k,i)=>(f[k]-M.mu[i])/M.sd[i]); const s=M.W.map((w,k)=>w.reduce((a,wi,i)=>a+wi*z[i],M.b[k]));
    const mx=Math.max(...s), e=s.map(v=>Math.exp(v-mx)), t=e.reduce((a,b)=>a+b,0); return {z,s,p:e.map(v=>v/t)}; }
  /* keep the largest 8-connected object and fill its holes (speckles), as imfill + bwareafilt */
  function clean(m,W,H){
    const lab=new Int32Array(W*H), st=[]; let best=0,bestN=0,id=0;
    for(let i=0;i<W*H;i++) if(m[i]&&!lab[i]){ id++; let n=0; st.push(i); lab[i]=id;
      while(st.length){ const p=st.pop(), x=p%W, y=(p/W)|0; n++;
        for(let dy=-1;dy<=1;dy++) for(let dx=-1;dx<=1;dx++){ const nx=x+dx, ny=y+dy; if(nx<0||ny<0||nx>=W||ny>=H) continue; const q=ny*W+nx; if(m[q]&&!lab[q]){ lab[q]=id; st.push(q); } } }
      if(n>bestN){ bestN=n; best=id; } }
    const out=new Uint8Array(W*H); for(let i=0;i<W*H;i++) out[i]=lab[i]===best?1:0;
    const bg=new Uint8Array(W*H); const q=[]; for(let x=0;x<W;x++){ q.push(x,(H-1)*W+x); } for(let y=0;y<H;y++){ q.push(y*W,y*W+W-1); }
    while(q.length){ const p=q.pop(); if(bg[p]||out[p]) continue; bg[p]=1; const x=p%W,y=(p/W)|0; if(x>0)q.push(p-1); if(x<W-1)q.push(p+1); if(y>0)q.push(p-W); if(y<H-1)q.push(p+W); }
    for(let i=0;i<W*H;i++) if(!bg[i]) out[i]=1; return out; }
  function run(cls,rot,seed,M,k){ const im=shoot(cls,rot,seed,k||1), g=gray(im), ge=equalize(g), h=hist(g), t=otsu(h);
    const m0=new Uint8Array(g.length); for(let i=0;i<g.length;i++) m0[i]=g[i]>t?1:0; const m=clean(m0,im.W,im.H); const r=measure(m,im.W,im.H);
    return {im,g,ge,h,t,m0,m,...r,cls:M?classify(r.f,M):null}; }
  return {GRAIN,shoot,gray,equalize,hist,otsu,measure,classify,run,FEAT};
})();
if(typeof module!=='undefined') module.exports=CVS;
