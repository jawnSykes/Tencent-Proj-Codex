import test from 'node:test';
import assert from 'node:assert/strict';
import { mergeScene, project, unprojectGround, move, anchorAt, localTime, trajectoryAt, FrameMetrics } from '../web/core.js';

const scene=mergeScene();
test('ground projection and unprojection agree across the movement plane',()=>{
  for(const x of [-3,0,3])for(const z of [-5,0,3]){
    const p=project([x,0,z],scene.camera,scene.output);
    const q=unprojectGround([p.x/scene.output.width,p.y/scene.output.height],scene.camera,scene.output);
    assert.ok(Math.abs(q[0]-x)<1e-10);assert.ok(Math.abs(q[1]-z)<1e-10);
  }
  assert.equal(project([0,3,10],scene.camera,scene.output),null);
  assert.equal(unprojectGround([.5,0],scene.camera,scene.output),null);
});
test('perspective scale grows toward camera and anchor remains on the ground',()=>{
  const height=(z)=>project([0,0,z],scene.camera,scene.output).y-project([0,2,z],scene.camera,scene.output).y;
  assert.ok(height(2)>height(0));assert.ok(height(0)>height(-2));
  const anchor=project([0,0,0],scene.camera,scene.output);assert.equal(anchor.x,640);assert.equal(anchor.y,360);
});
test('camera roll keeps projection invertible and rotates the image about its centre',()=>{
  const rolled=(roll)=>({...scene.camera,roll});
  for(const roll of [-20,-2.5,7.5,30])for(const x of [-3,0,3])for(const z of [-5,0,3]){
    const p=project([x,0,z],rolled(roll),scene.output);
    const q=unprojectGround([p.x/scene.output.width,p.y/scene.output.height],rolled(roll),scene.output);
    assert.ok(Math.abs(q[0]-x)<1e-9&&Math.abs(q[1]-z)<1e-9,`round trip at roll ${roll}`);
    // Roll rotates screen offsets only: radius from the image centre and optical depth are preserved.
    const p0=project([x,0,z],scene.camera,scene.output),c=[scene.output.width/2,scene.output.height/2];
    assert.ok(Math.abs(Math.hypot(p.x-c[0],p.y-c[1])-Math.hypot(p0.x-c[0],p0.y-c[1]))<1e-9);
    assert.ok(Math.abs(p.depth-p0.depth)<1e-12);
  }
  // Positive roll raises the camera's right side: a level ground line descends toward image right.
  const left=project([-3,0,0],rolled(10),scene.output),right=project([3,0,0],rolled(10),scene.output);
  assert.ok(right.y>left.y);
  const base=project([2,0.5,-1],scene.camera,scene.output),zero=project([2,0.5,-1],rolled(0),scene.output);
  assert.deepEqual(zero,base);assert.equal(mergeScene().camera.roll,0);
  assert.deepEqual(project([2,0.5,-1],(({roll,...c})=>c)(scene.camera),scene.output),base,'manifests without roll are unchanged');
  assert.throws(()=>mergeScene({camera:{roll:60}}),/Camera roll/);
  assert.throws(()=>mergeScene({camera:{roll:'5'}}),/Camera roll/);
});
test('explicit camera pitch overrides the look-at pitch and may look above the horizon',()=>{
  const lookAt=Math.atan2(scene.camera.height,scene.camera.distance-scene.camera.targetZ)*180/Math.PI;
  const same=project([1,0.4,-2],{...scene.camera,pitch:lookAt},scene.output),base=project([1,0.4,-2],scene.camera,scene.output);
  for(const key of ['x','y','depth'])assert.ok(Math.abs(same[key]-base[key])<1e-9);
  for(const pitch of [-5.9,0,12])for(const roll of [0,-3]){
    const camera={...scene.camera,pitch,roll};
    for(const [x,z] of [[0,4],[2,0],[-3,-8]]){
      const p=project([x,0,z],camera,scene.output);
      const q=unprojectGround([p.x/scene.output.width,p.y/scene.output.height],camera,scene.output);
      assert.ok(Math.abs(q[0]-x)<1e-9&&Math.abs(q[1]-z)<1e-9,`round trip at pitch ${pitch} roll ${roll}`);
    }
  }
  // Looking up 5.9 degrees puts the horizon below the image centre; rays above it miss the ground.
  const camera={...scene.camera,pitch:-5.9};
  const far=project([0,0,scene.camera.distance-1e6],camera,scene.output);
  assert.ok(far.y>scene.output.height/2);assert.equal(unprojectGround([.5,.5],camera,scene.output),null);
  assert.throws(()=>mergeScene({camera:{pitch:95}}),/Camera pitch/);assert.equal(mergeScene().camera.pitch,undefined);
  assert.equal(mergeScene({camera:{pitch:-5.9}}).camera.pitch,-5.9);
});
test('WASD speed is frame-rate independent and diagonal movement is normalized',()=>{
  for(const fps of [24,30,60,144]){
    let position=[0,0];for(let i=0;i<fps;i++)position=move(position,new Set(['KeyW','KeyD']),1/fps,2,scene.camera);
    assert.ok(Math.abs(Math.hypot(...position)-2)<1e-10);
    assert.ok(position[0]>0&&position[1]<0);
  }
  assert.ok(move([0,6.7],new Set(['KeyS']),1,4,scene.camera)[1]<=scene.camera.distance-1.25);
});
test('trajectory returns exactly to origin, regardless of sampling frequency',()=>{
  assert.deepEqual(trajectoryAt(0),[0,0]);assert.deepEqual(trajectoryAt(8),[0,0]);
  assert.deepEqual(trajectoryAt(12),[0,0]);assert.ok(trajectoryAt(2)[0]>0);assert.ok(trajectoryAt(5)[1]<0);
});
test('anchors interpolate at video timestamps and clamp outside the track',()=>{
  const track=[[0,.4,.8],[1,.6,.9],[3,.3,1]];
  const middle=anchorAt(track,.5,[0,0]);assert.equal(middle[0],.5);assert.ok(Math.abs(middle[1]-.85)<1e-12);assert.deepEqual(anchorAt(track,4,[0,0]),[.3,1]);
  assert.deepEqual(anchorAt(track,-1,[0,0]),[.4,.8]);assert.deepEqual(anchorAt([],1,[.5,.9]),[.5,.9]);
});
test('video time holds final frame by default and loops only when requested',()=>{
  assert.equal(localTime(5,3),2.999);assert.equal(localTime(5,3,true),2);assert.equal(localTime(-1,3),0);
  assert.equal(localTime(-1,3,true),2);
});
test('manifest rejects unsupported dimensions, invalid depth, and unsorted anchor tracks',()=>{
  assert.throws(()=>mergeScene({output:{height:600}}),/Output height/);
  assert.throws(()=>mergeScene({output:{width:1280.5}}),/integers/);
  assert.throws(()=>mergeScene({occlusion:{near:10,far:2}}),/exceed/);
  assert.throws(()=>mergeScene({object:{anchors:[[1,.5,.9],[0,.5,.9]]}}),/increasing/);
  assert.throws(()=>mergeScene({camera:{targetZ:10}}),/behind/);
  assert.throws(()=>mergeScene({shadow:{direction:[1,0]}}),/Z component/);
  assert.throws(()=>mergeScene({shadow:{softness:-1}}),/Shadow softness/);
  const a=mergeScene();a.object.position[0]=42;assert.equal(mergeScene().object.position[0],0);
});
test('metrics include stalls, compute percentiles, and bound storage',()=>{
  const m=new FrameMetrics(5);for(const dt of [10,10,10,10,60,500])m.push(dt,1,2);
  const r=m.summary();assert.equal(r.frames,5);assert.equal(r.fps,50);assert.equal(r.frameIntervalMs.p95,60);assert.equal(r.stallsOver50ms,1);assert.equal(r.gpuMs.mean,2);
});

test('lighting is off by default and partial lighting blocks merge with their defaults',async()=>{
  const {lightFromAngles,lightAngles,shadowFromLight,lightGroundOffset}=await import('../web/core.js');
  const plain=mergeScene();
  assert.equal(plain.lighting.enabled,false);assert.equal(plain.shadow.mode,'silhouette');
  assert.deepEqual([plain.appearance.contrast,plain.appearance.saturation],[1,1]);
  const lit=mergeScene({lighting:{enabled:true,key:{color:[2,2,2]}},shadow:{mode:'volume'}});
  assert.equal(lit.lighting.enabled,true);assert.deepEqual(lit.lighting.key.color,[2,2,2]);
  assert.equal(lit.lighting.key.direction.length,3,'missing key fields come from the defaults');
  assert.equal(lit.lighting.strength,.8);
  for(const bad of [{shadow:{mode:'ellipse'}},{lighting:{key:{direction:[0,-1,0]}}},{lighting:{key:{direction:[1,1,1]}}},
    {lighting:{strength:2}},{lighting:{groundMap:{src:'g.png',bounds:[1,0,0,1]}}},{appearance:{contrast:9}}])
    assert.throws(()=>mergeScene(bad),undefined,JSON.stringify(bad));
  // The default key light reproduces the bundled scenes' shadow direction.
  assert.deepEqual(shadowFromLight(plain.lighting.key.direction).map((v)=>+v.toFixed(2)),[.85,-.5]);
  for(const [az,el] of [[0,45],[90,30],[-120,60],[180,20]]){
    const L=lightFromAngles(az,el),back=lightAngles(L);
    assert.ok(Math.abs(Math.hypot(...L)-1)<1e-12);
    assert.ok(Math.abs(back.azimuth-az)<1e-9||Math.abs(Math.abs(back.azimuth-az)-360)<1e-9);assert.ok(Math.abs(back.elevation-el)<1e-9);
    const d=shadowFromLight(L);
    assert.ok(Math.abs(d[1])>=.08&&d.every((v)=>Math.abs(v)<=4),`guarded at ${az}/${el}`);
    mergeScene({shadow:{direction:d},lighting:{key:{direction:L}}});
  }
  // Side-on light: the z guard applies to the silhouette shadow only; the body-visibility offset stays exact.
  const side=lightFromAngles(90,30);
  assert.ok(Math.abs(shadowFromLight(side)[1])>=.08);assert.ok(Math.abs(lightGroundOffset(side)[1])<1e-9);
  assert.ok(Math.abs(lightGroundOffset(side)[0]+Math.cos(Math.PI/6)/Math.sin(Math.PI/6))<1e-9);
});
