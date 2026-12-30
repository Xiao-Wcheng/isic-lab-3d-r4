import * as T from './three.js';

// Static, double-sided, triangle-coloured lab meshes in world coordinates.
// One transformation per shared vertex. Both sides' lighting is baked once.
const lut = new Uint8Array(4097);
for(let i=0;i<lut.length;i++){
  const c=i/4096;
  lut[i]=Math.round(255*(c<=.0031308?12.92*c:1.055*Math.pow(c,1/2.4)-.055));
}
const channel=x=>lut[Math.min(4096,Math.max(0,(x*4096+.5)|0))];
const rgb=(r,g,b)=>channel(r)|(channel(g)<<8)|(channel(b)<<16)|0xff000000;
function bake(g){
  const p=g.attributes.position.array, c=g.attributes.color.array;
  if(!g.attributes.normal)g.computeVertexNormals();
  const n=g.attributes.normal.array, size=p.length/9;
  const indices=new Uint32Array(size*3), colors=new Uint32Array(size*2);
  const table=new Map(), tmp=new Float32Array(p.length);
  let count=0;
  for(let j=0,i=0;j<p.length;j+=3,i++){
    const x=p[j],y=p[j+1],z=p[j+2];
    // Room coordinates were decoded from unsigned 16-bit triplets.
    const key=Math.round(x*6000)*4294967296+Math.round(y*6000)*65536+Math.round(z*16000);
    let k=table.get(key);
    if(k===undefined){
      k=count;table.set(key,k);
      tmp[count++]=x;tmp[count++]=y;tmp[count++]=z;
    }
    indices[i]=k;
  }
  for(let i=0,j=0;i<size;i++,j+=9){
    const x=n[j],y=n[j+1],z=n[j+2];
    for(let s=0;s<2;s++){
      const sign=1-2*s,up=z*sign;
      const a=Math.max(0,sign*(-.359*x-.225*y+.906*z));
      const b=Math.max(0,sign*(.468*x+.749*y+.468*z));
      const light=.576+.085*up+.35*a+.275*b;
      colors[2*i+s]=rgb(c[j]*(light-.018*b),c[j+1]*light,c[j+2]*(light+.041-.045*a));
    }
  }
  return {v:tmp.slice(0,count),p:new Float32Array(count),indices,colors};
}

function raster(mesh,M,w,h,depth,pixels){
  const {v,p,indices,colors}=mesh;
  const sx=w*.5,sy=h*.5;
  for(let i=0;i<v.length;i+=3){
    const x=v[i],y=v[i+1],z=v[i+2];
    p[i]=sx*(M[0]*x+M[4]*y+M[8]*z+M[12]+1)-.5;
    p[i+1]=sy*(1-M[1]*x-M[5]*y-M[9]*z-M[13])-.5;
    p[i+2]=M[2]*x+M[6]*y+M[10]*z+M[14];
  }
  for(let i=0,t=0;i<indices.length;i+=3,t+=2){
    const a=indices[i],b=indices[i+1],c=indices[i+2];
    let ax=p[a],bx=p[b],cx=p[c];
    if(Math.min(ax,bx,cx)>w-1||Math.max(ax,bx,cx)<0)continue;
    let ay=p[a+1],by=p[b+1],cy=p[c+1];
    const start=Math.max(0,Math.ceil(Math.min(ay,by,cy)));
    const end=Math.min(h-1,Math.floor(Math.max(ay,by,cy)));
    if(start>end)continue;
    const det=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax);
    if(Math.abs(det)<1e-7)continue;
    const color=colors[t+(det>0?1:0)],az=p[a+2],dzb=p[b+2]-az,dzc=p[c+2]-az;
    const zx=(dzb*(cy-ay)-dzc*(by-ay))/det;
    const zy=(dzc*(bx-ax)-dzb*(cx-ax))/det;
    const origin=az-zx*ax-zy*ay;
    let q;
    if(ay>by){q=by;by=ay;ay=q;q=bx;bx=ax;ax=q}
    if(by>cy){q=by;by=cy;cy=q;q=bx;bx=cx;cx=q}
    if(ay>by){q=by;by=ay;ay=q;q=bx;bx=ax;ax=q}
    const ac=(cx-ax)/(cy-ay),ab=by===ay?0:(bx-ax)/(by-ay),bc=cy===by?0:(cx-bx)/(cy-by);
    for(let y=start;y<=end;y++){
      const u=ax+(y-ay)*ac, v=y<by?ax+(y-ay)*ab:bx+(y-by)*bc;
      const l=Math.max(0,Math.ceil(Math.min(u,v))), r=Math.min(w-1,Math.floor(Math.max(u,v)));
      let z=origin+y*zy+l*zx;
      for(let j=y*w+l,last=y*w+r;j<=last;j++,z+=zx){
        if(z>=-1&&z<=1&&z<depth[j]){pixels[j]=color;depth[j]=z}
      }
    }
  }
}

export class SoftRenderer{
  constructor(){
    this.domElement=document.createElement('canvas');
    this.ctx=this.domElement.getContext('2d',{alpha:false});
    if(!this.ctx)throw new Error('Canvas 2D unavailable');
    this.cache=new WeakMap();this.shadowMap={};this.ratio=1;
    this.m=new T.Matrix4();this.setClearColor(0xedf2f6);
  }
  setPixelRatio(value){this.ratio=Math.max(1,Math.min(2,value||1))}
  setClearColor(color){const c=new T.Color(color);this.bg=rgb(c.r,c.g,c.b)}
  setSize(width,height,style=true){
    this.w=Math.max(1,width);this.h=Math.max(1,height);
    if(style){this.domElement.style.width=this.w+'px';this.domElement.style.height=this.h+'px'}
    this.allocate(1350000);
  }
  allocate(limit){
    const s=Math.min(this.ratio,Math.sqrt(limit/(this.w*this.h)));
    const w=Math.max(1,Math.round(this.w*s)),h=Math.max(1,Math.round(this.h*s));
    if(this.image&&this.image.width===w&&this.image.height===h)return;
    this.domElement.width=w;this.domElement.height=h;
    this.image=this.ctx.createImageData(w,h);
    this.depth=new Float32Array(w*h);this.pixels=new Uint32Array(this.image.data.buffer);
  }
  paint(scene,cam){
    cam.updateMatrixWorld();
    const m=this.m.multiplyMatrices(cam.projectionMatrix,cam.matrixWorldInverse).elements;
    this.pixels.fill(this.bg);this.depth.fill(Infinity);
    for(const o of scene.children){
      if(!o.visible||!o.isMesh||o.material.transparent||!o.geometry.attributes.color)continue;
      let mesh=this.cache.get(o.geometry);
      if(!mesh){mesh=bake(o.geometry);this.cache.set(o.geometry,mesh)}
      raster(mesh,m,this.image.width,this.image.height,this.depth,this.pixels);
    }
    this.ctx.putImageData(this.image,0,0);
  }
  render(scene,cam){
    if(!this.image)this.setSize(300,150);
    clearTimeout(this.rest);
    const now=performance.now(),moving=now-this.last<160;
    this.allocate(moving?310000:1350000);
    this.paint(scene,cam);
    this.last=performance.now();
    if(moving)this.rest=setTimeout(()=>{
      if(this.image.width*this.image.height<310000*.99)return;
      this.allocate(1350000);this.paint(scene,cam);
    },140);
  }
  dispose(){clearTimeout(this.rest);this.cache=new WeakMap()}
}
