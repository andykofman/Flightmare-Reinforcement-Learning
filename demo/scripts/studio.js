import * as T from 'three';
import {RoundedBoxGeometry} from './node_modules/three/examples/jsm/geometries/RoundedBoxGeometry.js'
const data=await (await fetch('rollouts.json')).json(),P=Math.PI
const gl=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true})
gl.setSize(1280,680)
const sc=new T.Scene(),cam=new T.PerspectiveCamera(43,1280/680,.02,60),drone=new T.Group()
sc.add(drone)
cam.up.set(0,0,1);cam.position.set(3,-5,2.3);cam.lookAt(0,0,0);cam.updateMatrixWorld()
const mat=(c)=>new T.MeshPhongMaterial({color:c,specular:0x505452,shininess:28})
const carbon=mat(0x212730),black=mat(0x101517),alloy=mat(0x89959b),white=mat(0xe7e4d8),hot=mat(0xe25113)
function mesh(geo,m,x,y,z,par=drone){const o=new T.Mesh(geo,m);o.position.set(x,y,z);par.add(o);return o}
const box=(x,y,z,a,b,c,m,r=.001,par)=>mesh(new RoundedBoxGeometry(a,b,c,r>.004?2:1,r),m,x,y,z,par)
const cyl=(x,y,z,r,h,m)=>{let o=mesh(new T.CylinderGeometry(r,r,h,32),m,x,y,z);o.rotation.x=P/2;return o}
const arm=(x,y,z,x1,y1,z1,w,m)=>{let d=new T.Vector3(x1-x,y1-y,z1-z),o=box((x+x1)/2,(y+y1)/2,(z+z1)/2,d.length(),w,w,m,w*.3);o.quaternion.setFromUnitVectors(new T.Vector3(1,0,0),d.normalize());return o}
const lamp=(x,y,z,m,p)=>{let o=new T.DirectionalLight(m,p);o.position.set(x,y,z);sc.add(o)}
sc.add(new T.AmbientLight(0xc9dfec,1.1));lamp(-2,-4,6,0xfff2d8,2.05);lamp(-3,4,1.8,0xb9e3ff,3.8);lamp(6,1,2,0xffdabe,1.45)
box(0,0,0,.206,.091,.05,black,.018)
box(-.005,0,.024,.201,.104,.045,white,.019)
box(-.004,0,.045,.136,.074,.012,carbon,.006)
box(-.005,0,.058,.099,.065,.023,black,.005)
for(let x of [-.037,.027]) box(x,0,.059,.011,.068,.026,hot,.003)
for(let x of [-.09,.069])box(x,0,.032,.013,.102,.022,hot,.004)
for(let i=0;i<5;i++)box(-.016+i*.006,0,.07,.003,.038,.001,alloy)
box(.093,0,-.015,.047,.062,.05,carbon,.009)
for(const [x,r,h,m] of [[.118,.023,.012,alloy],[.126,.021,.012,black],[.132,.014,.002,mat(0x123e50)],[.134,.009,.002,black]])cyl(x,0,-.011,r,h,m).rotation.z=P/2
for(const s of [-1,1]){
 arm(-.08,s*.033,.022,-.145,s*.061,.082,.005,black)
 arm(-.14,s*.059,.078,-.148,s*.063,.085,.009,alloy)
 for(let j=0;j<6;j++)box(-.04+j*.012,s*.049,.018,.006,.006,.014,black)
 for(const k of [-1,1]){
 const x=k*.148,y=s*.148
 arm(.032*k,.029*s,0,x,y,.008,.025,carbon)
 arm(.048*k,.045*s,.013,x,y,.02,.006,alloy)
 arm(.076*k,.071*s,.014,x*.85,y*.85,.021,.004,hot)
 arm(.071*k,.028*s,-.01,.09*k,.067*s,-.078,.009,black)
 cyl(x,y,.009,.026,.023,black)
 cyl(x,y,.022,.023,.009,k===1?hot:white)
 cyl(x,y,.033,.021,.016,carbon)
 cyl(x,y,.043,.017,.005,alloy)
 cyl(x,y,.05,.008,.01,black)
 cyl(x,y,.055,.004,.004,alloy)
 for(let m=0;m<8;m++)cyl(x+.013*Math.cos(m*P/4),y+.013*Math.sin(m*P/4),.046,.0023,.001,black)
 mesh(new T.RingGeometry(.018,.128,64),new T.MeshBasicMaterial({color:0xcad0ce,transparent:true,opacity:.095,side:T.DoubleSide,depthWrite:false}),x,y,.049)
 for(let r of [.11,.124,.127])mesh(new T.RingGeometry(r,r+.0014,64),new T.MeshBasicMaterial({color:r===.11?0xff6e30:0xdce6e7,transparent:true,opacity:.24,side:T.DoubleSide,depthWrite:false}),x,y,.05)
 for(let j=0;j<4;j++)mesh(new T.RingGeometry(.035,.123,24,1,j*P*.5+s*k*.42,.6),new T.MeshBasicMaterial({color:0x242727,transparent:true,opacity:.15,side:T.DoubleSide,depthWrite:false}),x,y,.051)
 }
 arm(-.114,.068*s,-.08,.114,.068*s,-.08,.011,carbon)
 arm(.11,.068*s,-.08,.124,.068*s,-.069,.01,hot)
}
const W=1280,H=800,canvas=document.createElement('canvas');canvas.width=W;canvas.height=H
const c=canvas.getContext('2d')
import {mergeGeometries} from './node_modules/three/examples/jsm/utils/BufferGeometryUtils.js'
sc.fog=new T.FogExp2(0x233639,.071)
sc.background=new T.Color(0xb1c1c3)
function paint(w,h,fn){
const el=document.createElement('canvas');el.width=w;el.height=h
const t=el.getContext('2d');fn(t)
const img=t.getImageData(0,0,w,h)
for(let i=0;i<img.data.length;i+=4){const n=(Math.random()-.5)*13;for(let j=0;j<3;j++)img.data[i+j]+=n}
t.putImageData(img,0,0)
const tex=new T.CanvasTexture(el);tex.colorSpace=T.SRGBColorSpace;tex.anisotropy=1
return new T.MeshBasicMaterial({map:tex})
}
const floor=paint(2048,2048,t=>{
t.translate(1024,1024)
const g=t.createRadialGradient(0,0,0,0,0,1290);g.addColorStop(0,'#688080');g.addColorStop(1,'#243234')
t.fillStyle=g;t.fillRect(-1024,-1024,2048,2048)
for(let j=-8;j<9;j++){
t.fillStyle='#24353988';t.fillRect(j*128,-1024,2,2048);t.fillRect(-1024,j*128,2048,2)
for(let i=-8;i<9;i++){t.fillStyle='#dbe4d8a0';t.fillRect(j*128-7,i*128,16,2);t.fillRect(j*128,i*128-7,2,16)}
}
for(let i=0;i<4;i++){t.rotate(P/2);t.fillStyle='#ed864c';t.fillRect(-900,-900,1800,8);t.fillRect(-4,126,8,92);t.fillStyle='#e6e6d9';t.fillRect(-660,650,1320,5)
for(let j=-600;j<=600;j+=32)t.fillRect(j,658,2,j%128?10:25)}
for(let r of [18,144,165,384]){t.beginPath();t.arc(0,0,r,0,P*2);t.strokeStyle=r===144?'#ff9859':'#e2e4d6';t.lineWidth=r===144?10:3;t.stroke()}
t.transform(1,0,-.48,1,0,0);t.fillStyle='#fdf1c523'
for(let j=-4;j<=4;j++)t.fillRect(j*182-72,-1200,160,2400)
})
mesh(new T.PlaneGeometry(16,16),floor,0,0,0,sc)
const wall=paint(2048,1152,t=>{
const g=t.createLinearGradient(0,0,0,1152);for(let [p,c] of [[0,'#152529'],[.22,'#75888a'],[.45,'#445557'],[1,'#202c2e']])g.addColorStop(p,c)
t.fillStyle=g;t.fillRect(0,0,2048,1152)
t.fillStyle='#1c2c30';t.fillRect(0,927,2048,225)
for(let i=0;i<2048;i+=16){t.fillStyle='#101e202f';t.fillRect(i,0,3,1152)}
for(let j=0;j<4;j++){
let x=j*512
for(let i=0;i<6;i++){
const l=t.createLinearGradient(0,100,0,310);l.addColorStop(0,'#87adb8');l.addColorStop(1,'#f0f9f6')
t.fillStyle=l;t.fillRect(x+25+i*78,115,73,172)}
t.fillStyle='#eb8647';t.fillRect(x,510,512,5)
t.fillStyle='#d1d7ca';t.font='bold 110px sans-serif';t.fillText('0'+(j+1),x+70,470)
for(let i=1;i<=8;i++){t.fillStyle='#d1d7ca';t.font='24px monospace';t.fillText(i+' m',x+360,1160-i*128)
for(let k=0;k<10;k++)t.fillRect(x+418,1152-i*128+12.8*k,k===0?60:18,2)}
if(j%2){t.fillStyle='#101a1d';t.fillRect(x+47,730,285,422);for(let i=0;i<29;i++){t.fillStyle='#526163';t.fillRect(x+58,741+i*14,262,12)}}
}
})
const batches={}
function beam(parent,x,y,z,w,h,d,col,angle=0){
const geo=new T.BoxGeometry(w,h,d);geo.rotateY(angle);geo.translate(x,y,z);geo.applyMatrix4(parent.matrix)
;(batches[col]??=[]).push(geo)
}
for(let j=0;j<4;j++){
const group=new T.Group();group.rotation.z=j*P/2;group.updateMatrix();sc.add(group)
mesh(new T.PlaneGeometry(16,9),wall,0,8,4.5,group).rotation.x=P/2
for(let x=-8;x<8;x+=4){
beam(group,x,7.83,4.5,.2,.31,9,0x1b282c)
beam(group,x,7.63,4.5,.33,.06,9,0x34464a)
beam(group,x,7.59,5,.34,.02,.19,0xdc5927)
beam(group,x,7.59,.68,.34,.03,1.25,0xe58138)
}
for(let h of [.12,5.1,6.48,8.2])beam(group,0,7.87,h,16,.24,.08,0x29383b)
for(let x=-7;x<8;x+=2)beam(group,x,7.57,6.4,1.5,.12,.045,0xe4fafa)
if(j%2===0)for(let y=-6;y<7;y+=4){
beam(group,0,y,8.4,16,.14,.16,0x243236)
for(let x=-7.5;x<8;x++)beam(group,x,y,8.7,1.18,.06,.08,0x344448,x%2>0?0.52:-.52)
}
}
beam(sc,0,0,9,16,16,.1,0x23353a)
for(const [col,geos] of Object.entries(batches))mesh(mergeGeometries(geos),new T.MeshLambertMaterial({color:+col}),0,0,0,sc)
const shadow=mesh(new T.CircleGeometry(.47,48),new T.MeshBasicMaterial({color:0x0d1619,transparent:true,opacity:.28}),0,0,.005,sc)
const accent='#ff9963'
const line=(x,y,a,b,col,w=1)=>{c.strokeStyle=col;c.lineWidth=w;c.beginPath();c.moveTo(x,y);c.lineTo(a,b);c.stroke()}
const txt=(s,x,y,size,col='#eeeadd',align='left')=>{c.fillStyle=col;c.textAlign=align;c.font='500 '+size+'px sans-serif';c.fillText(s,x,y)}
const proj=([x,y,z])=>{let pt=new T.Vector3(x,y,z).project(cam);return [640+pt.x*640,340-pt.y*340]}
const shade=c.createLinearGradient(0,0,0,148);shade.addColorStop(0,'#081514e6');shade.addColorStop(1,'#08151400')
const rest=-new T.Box3().setFromObject(drone,true).min.z
console.log('skid clearance',rest)
const smooth=v=>v*v*v*(10-15*v+6*v*v)
const blend=(a,b,w)=>a+(b-a)*w
const contacts=[-1,1].map(s=>{
 const o=mesh(new T.CircleGeometry(1,48),new T.MeshBasicMaterial({color:0x050808,transparent:true,opacity:.5}),0,0,.001,sc)
 o.scale.set(.131,.012,1);return o
})
window.draw=(run,i)=>{
const lead=i<0, t=Math.min(1,Math.max(0,1+i/180)), u=Math.max(0,i/300)
const r=data[run],q=smooth(t),first=r[0]
const point=lead?first.slice(0,3).map((v,j)=>{
 const v0=j===2?rest:v, velocity=(r[1][j]-v)*50
 return blend(v0,v,q)+3.6*velocity*t**3*(t-1)*(4-3*t)
}):r[i]
const [x,y,z]=point
const angle=[.5,1.45,.55,.77,1.25][run]
const theta=angle+(run%2?-1:1)*(.97*u-.42*(1-q))
const startPitch=[.95,.22,.44,.65,.93][run]
const pitch=blend(.21,startPitch,q)+(.18-startPitch)*Math.sin(u*P*.5)
const radius=blend(1.08,1.16+([2.55,2.15,2.4,3.2,2.55][run]-1.16)*Math.pow(1-u,3),q)
const center=new T.Vector3(x,y,z).lerp(new T.Vector3(0,0,5),.45*smooth(Math.max(0,2*t-1)))
cam.position.set(Math.sin(theta)*Math.cos(pitch),-Math.cos(theta)*Math.cos(pitch),Math.sin(pitch)).multiplyScalar(radius).add(center)
cam.lookAt(center);cam.updateMatrixWorld()
drone.position.set(x,y,z)
const orientation=row=>new T.Quaternion().setFromEuler(new T.Euler(row[5],row[4],row[3],'ZYX'))
if(lead)drone.quaternion.identity().slerp(orientation(first),smooth(Math.max(0,3*t-2)))
else drone.quaternion.copy(orientation(point))
const h=Math.max(0,z-rest)
contacts.forEach((o,j)=>{o.position.set(x,y+(2*j-1)*.068,.001);o.material.opacity=.65*Math.exp(-h*17)})
shadow.position.set(x+.064*h,y+.03*h,.0005)
shadow.scale.setScalar(.48+.52*Math.min(1,h/4))
shadow.material.opacity=.28
gl.render(sc,cam)
c.drawImage(gl.domElement,0,0);c.fillStyle=shade;c.fillRect(0,0,W,148)
const [tx,ty]=proj([0,0,5]),[px,py]=proj([x,y,z])
c.save();c.shadowBlur=4;c.shadowColor='#000'
c.beginPath();for(let j=Math.max(0,i-115);j<=i;j++)c.lineTo(...proj(data[run][j]))
c.lineWidth=3;c.strokeStyle='#ffd0acbb';c.stroke()
c.globalAlpha=smooth(Math.max(0,Math.min(1,(t-.72)/.18)))
if(c.globalAlpha>0){
for(let k=0;k<4;k++){c.beginPath();c.arc(tx,ty,39,k*P/2+.15,(k+1)*P/2-.15);c.strokeStyle=accent;c.lineWidth=3;c.stroke()}
line(tx-10,ty,tx+10,ty,accent,3);line(tx,ty-10,tx,ty+10,accent,3)
if(i<65){let sign=run===0?1:-1;c.globalAlpha*=Math.min(1,(65-i)/24);txt('TARGET',tx,ty+sign*65+7,22,accent,'center')}
}
c.restore()
txt(lead?'FLIGHTMARE    /    ILLUSTRATED TAKEOFF':'FLIGHTMARE    /    SIMULATION REPLAY',42,53,23)
txt('0'+(run+1)+'   /   05',1238,53,25,'#efeee5','right')
c.fillStyle='#131c1b';c.fillRect(0,680,W,120)
const dist=Math.hypot(x,y,z-5)*100
txt(lead?'Takeoff':'Replay',42,720,22,'#aebeb9');txt(((lead?i+200:i)*.02).toFixed(2)+' s',42,772,36)
txt('Distance to target',246,720,22,'#aebeb9');txt(dist.toFixed(2)+' cm',246,772,36,accent)
txt('Center height',560,720,22,'#aebeb9');txt(z.toFixed(2)+' m',560,772,36)
txt('Ahmed Hany Aly',1232,758,29,'#edece2','right')
line(0,680,W,680,'#71837d',2);line(0,680,(i+202)*W/500,680,accent,4)
return canvas.toDataURL('image/jpeg',.945).split(',')[1]}
