import { useEffect, useMemo, useRef } from 'react';
import type { ElementRef } from 'react';
import { Canvas, ThreeEvent, useThree } from '@react-three/fiber';
import { GizmoHelper, GizmoViewport, Html, Line, OrbitControls, OrthographicCamera, PerspectiveCamera } from '@react-three/drei';
import { Camera, Focus, Grid3X3, Maximize2, Minimize2, Scan, View } from 'lucide-react';
import * as THREE from 'three';
import type { CameraPreset, Evaluation, Vec3, WorkspaceData } from '../types';
import { MODEL_COLORS, REFERENCE_COLOR } from '../utils/colors';
import { useLabStore } from '../store/labStore';

type Capture = { gl: THREE.WebGLRenderer; scene: THREE.Scene; camera: THREE.Camera };

function Tube({ points, color, radius, opacity = 1 }: { points: Vec3[]; color: string; radius: number; opacity?: number }) {
  const geometry = useMemo(() => {
    const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p)));
    return new THREE.TubeGeometry(curve, Math.max(64, points.length * 2), radius, 12, false);
  }, [points, radius]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  return <mesh geometry={geometry}>
    <meshStandardMaterial color={color} roughness={0.62} metalness={0.18} transparent={opacity < 1} opacity={opacity} />
  </mesh>;
}

function Base({ curve }: { curve: Vec3[] }) {
  const position = useMemo(() => {
    const start = new THREE.Vector3(...curve[0]);
    const tangent = new THREE.Vector3(...curve[1]).sub(start).normalize();
    return { point: start.clone().addScaledVector(tangent, -3),
      rotation: new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent) };
  }, [curve]);
  return <mesh position={position.point} quaternion={position.rotation}>
    <cylinderGeometry args={[9, 10, 6, 32]} />
    <meshStandardMaterial color="#585d5b" metalness={0.32} roughness={0.6} />
  </mesh>;
}

function Marker({ position, kind, color }: { position: Vec3; kind: 'pcc' | 'reference' | 'selected'; color: string }) {
  if (kind === 'reference') return <group position={position}>
    <mesh><sphereGeometry args={[2.8, 14, 14]} /><meshBasicMaterial color="#18191a" /></mesh>
    <mesh><torusGeometry args={[2.8, 0.55, 8, 24]} /><meshBasicMaterial color={color} /></mesh>
  </group>;
  if (kind === 'selected') return <mesh position={position}>
    <octahedronGeometry args={[2.5]} /><meshStandardMaterial color={color} roughness={0.45} emissive={color} emissiveIntensity={0.12} />
  </mesh>;
  return <mesh position={position}>
    <sphereGeometry args={[2.25, 16, 16]} /><meshStandardMaterial color={color} roughness={0.5} />
  </mesh>;
}

function WorkspaceCloud({ data, colorMode, onSelect }: {
  data: WorkspaceData; colorMode: 'neutral' | 'error' | 'plane'; onSelect: (index: number) => void;
}) {
  const geometry = useMemo(() => {
    const result = new THREE.BufferGeometry();
    const positions = new Float32Array(data.points.length * 3);
    const colors = new Float32Array(data.points.length * 3);
    const low = new THREE.Color('#86b89b');
    const high = new THREE.Color('#d47a73');
    for (let i = 0; i < data.points.length; i++) {
      const point = data.points[i];
      positions.set(point.position_mm, i * 3);
      let color = new THREE.Color('#a9aaa4');
      if (colorMode === 'error') color = low.clone().lerp(high, Math.min(1, point.error_norm_mm / Math.max(data.error_p95_mm, 1e-6)));
      if (colorMode === 'plane') {
        const palette: Record<string, string> = { 'L1+L2': '#a995c4', 'L1+L3': '#c7ae70', 'L2+L3': '#86b89b' };
        color = new THREE.Color(palette[point.actuation_plane] ?? '#9eaaa9');
      }
      colors.set(color.toArray(), i * 3);
    }
    result.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    result.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    result.computeBoundingSphere();
    return result;
  }, [data, colorMode]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  return <points geometry={geometry} onClick={(event: ThreeEvent<MouseEvent>) => {
    if (event.index != null) { event.stopPropagation(); onSelect(data.points[event.index].index); }
  }}>
    <pointsMaterial size={2.2} sizeAttenuation vertexColors transparent opacity={0.7} depthWrite={false} />
  </points>;
}

function CameraControl({ evaluation, cloud, preset, context }: {
  evaluation: Evaluation | null; cloud: WorkspaceData | null;
  preset: { preset: CameraPreset; id: number }; context: string;
}) {
  const { camera, size } = useThree();
  const controls = useRef<ElementRef<typeof OrbitControls>>(null);
  const last = useRef('');
  useEffect(() => {
    if (!evaluation) return;
    const key = `${context}:${preset.id}:${camera.uuid}`;
    if (last.current === key) return;
    last.current = key;
    const points = [...evaluation.pcc_curve_mm, evaluation.pcc_endpoint_mm, evaluation.selected_endpoint_mm];
    if (preset.preset === 'workspace' && cloud) {
      for (const point of cloud.points) points.push(point.position_mm);
    }
    const box = new THREE.Box3().setFromPoints(points.map((p) => new THREE.Vector3(...p)));
    const center = box.getCenter(new THREE.Vector3());
    const span = box.getSize(new THREE.Vector3()).length();
    const distance = Math.max(120, span * (preset.preset === 'workspace' ? 1.15 : 1.35));
    const vectors: Record<CameraPreset, Vec3> = {
      isometric: [1.1, -1.35, 0.95], front: [0, -1, 0.12], side: [1, 0, 0.12],
      top: [0.01, 0.01, 1], focus: [1.1, -1.35, 0.95], workspace: [1.1, -1.35, 0.95],
    };
    const direction = new THREE.Vector3(...vectors[preset.preset]).normalize();
    camera.up.set(0, 0, 1);
    camera.position.copy(center.clone().addScaledVector(direction, distance));
    if (camera instanceof THREE.OrthographicCamera) {
      const extent = Math.max(90, span * 0.75);
      const aspect = size.width / Math.max(size.height, 1);
      camera.left = -extent * aspect;
      camera.right = extent * aspect;
      camera.top = extent;
      camera.bottom = -extent;
      camera.updateProjectionMatrix();
    }
    camera.lookAt(center);
    controls.current?.target.copy(center);
    controls.current?.update();
  }, [camera, cloud, context, evaluation, preset, size.height, size.width]);
  return <OrbitControls ref={controls} makeDefault enableDamping dampingFactor={0.08} screenSpacePanning minDistance={25} maxDistance={1200} />;
}

function Scene({ evaluation, cloud, onSelect, onReady, context }: {
  evaluation: Evaluation | null; cloud: WorkspaceData | null;
  onSelect: (index: number) => void; onReady: (capture: Capture) => void; context: string;
}) {
  const state = useLabStore();
  const { gl, scene, camera } = useThree();
  useEffect(() => { onReady({ gl, scene, camera }); }, [gl, scene, camera, onReady]);
  return <>
    <color attach="background" args={['#18191a']} />
    <ambientLight intensity={0.8} />
    <directionalLight position={[90, -110, 180]} intensity={1.5} />
    <directionalLight position={[-90, 60, 110]} intensity={0.55} />
    <PerspectiveCamera makeDefault={state.projection === 'perspective'} position={[145, -160, 140]} fov={42} near={0.1} far={3000} up={[0, 0, 1]} />
    <OrthographicCamera makeDefault={state.projection === 'orthographic'} position={[145, -160, 140]} near={0.1} far={3000} up={[0, 0, 1]} />
    {evaluation && <>
      {state.showGrid && <gridHelper args={[220, 22, '#494c4a', '#303331']} position={[evaluation.pcc_curve_mm[0][0], evaluation.pcc_curve_mm[0][1], evaluation.pcc_curve_mm[0][2]]} rotation={[Math.PI / 2, 0, 0]} />}
      <axesHelper args={[18]} position={evaluation.pcc_curve_mm[0]} />
      <Base curve={evaluation.pcc_curve_mm} />
      {state.showPcc && <Tube points={evaluation.pcc_curve_mm} color="#a8aeaa" radius={2.4} />}
      {state.mode === 'synthetic' && state.showReference && evaluation.synthetic_reference_curve_mm &&
        <Tube points={evaluation.synthetic_reference_curve_mm} color={REFERENCE_COLOR} radius={0.6} opacity={0.75} />}
      {state.showPcc && <Marker kind="pcc" position={evaluation.pcc_endpoint_mm} color={MODEL_COLORS.PCC} />}
      {state.showReference && evaluation.reference_endpoint_mm && <Marker kind="reference" position={evaluation.reference_endpoint_mm} color={REFERENCE_COLOR} />}
      {state.showSelected && evaluation.model !== 'PCC' && <Marker kind="selected" position={evaluation.selected_endpoint_mm} color={MODEL_COLORS[evaluation.model] ?? MODEL_COLORS.FFNN} />}
      {state.showLabels && <>
        <Html position={evaluation.pcc_endpoint_mm} distanceFactor={22}><span className="scene-point-label">PCC</span></Html>
        {evaluation.reference_endpoint_mm && <Html position={evaluation.reference_endpoint_mm} distanceFactor={22}><span className="scene-point-label">{evaluation.mode === 'physical' ? 'Measured' : 'Synthetic'}</span></Html>}
        {evaluation.model !== 'PCC' && <Html position={evaluation.selected_endpoint_mm} distanceFactor={22}><span className="scene-point-label">{evaluation.model}</span></Html>}
      </>}
      {state.showVectors && evaluation.reference_endpoint_mm && <>
        <Line points={[evaluation.pcc_endpoint_mm, evaluation.reference_endpoint_mm]} color={MODEL_COLORS.PCC} lineWidth={1.5} />
        {evaluation.model !== 'PCC' && <Line points={[evaluation.selected_endpoint_mm, evaluation.reference_endpoint_mm]} color={MODEL_COLORS[evaluation.model] ?? MODEL_COLORS.FFNN} lineWidth={1.5} />}
      </>}
      {state.showVectors && evaluation.model !== 'PCC' && <Line points={[evaluation.pcc_endpoint_mm, evaluation.selected_endpoint_mm]} color="#9eaaa9" lineWidth={1} dashed dashSize={2} gapSize={1.5} />}
      {state.mode === 'physical' && state.cloudMode !== 'off' && cloud && <WorkspaceCloud data={cloud} colorMode={state.cloudColor} onSelect={onSelect} />}
      <CameraControl evaluation={evaluation} cloud={cloud} preset={state.cameraRequest} context={context} />
    </>}
    <GizmoHelper alignment="bottom-left" margin={[75, 70]}><GizmoViewport axisColors={['#ca7975', '#8eb49a', '#799bc4']} labelColor="#151515" /></GizmoHelper>
  </>;
}

export function RobotViewport({ evaluation, cloud, onSelect, loading }: {
  evaluation: Evaluation | null; cloud: WorkspaceData | null; onSelect: (index: number) => void; loading: boolean;
}) {
  const state = useLabStore();
  const capture = useRef<Capture | null>(null);
  const ready = (value: Capture) => { capture.current = value; };
  const exportViewport = () => {
    const current = capture.current;
    if (!current) return;
    current.gl.render(current.scene, current.camera);
    const link = document.createElement('a');
    link.href = current.gl.domElement.toDataURL('image/png');
    link.download = `continuum-lab-${state.mode}-${state.experiment}.png`;
    link.click();
  };
  return <section className={`viewport ${state.viewportMaximized ? 'viewport-maximized' : ''}`} aria-label="3D robot viewport">
    <Canvas dpr={[1, 1.8]} gl={{ antialias: true, alpha: false, preserveDrawingBuffer: false }} fallback={<div className="viewport-empty">WebGL is unavailable. Model coordinates remain in the inspector.</div>}>
      <Scene evaluation={evaluation} cloud={cloud} onSelect={onSelect} onReady={ready} context={`${state.mode}:${state.experiment}`} />
    </Canvas>
    <div className="viewport-toolbar">
      {(['isometric', 'front', 'side', 'top', 'focus', 'workspace'] as CameraPreset[]).map((preset) =>
        <button key={preset} className="icon-button" title={`${preset[0].toUpperCase()}${preset.slice(1)} view`} aria-label={`${preset} view`} onClick={() => state.requestCamera(preset)}>
          {preset === 'focus' ? <Focus size={16} /> : preset === 'workspace' ? <Scan size={16} /> : <View size={16} />}
          <span className="camera-label">{preset === 'isometric' ? 'ISO' : preset === 'workspace' ? 'FIT' : preset.slice(0, 3).toUpperCase()}</span>
        </button>)}
      <span className="toolbar-divider" />
      <button className="icon-button" title="Toggle projection" aria-label="Toggle projection" onClick={() => state.setProjection(state.projection === 'perspective' ? 'orthographic' : 'perspective')}><Grid3X3 size={16} /></button>
      <button className="icon-button" title="Export 3D viewport PNG" aria-label="Export 3D viewport PNG" onClick={exportViewport}><Camera size={16} /></button>
      <button className="icon-button" title={state.viewportMaximized ? 'Restore viewport' : 'Maximize viewport'} aria-label={state.viewportMaximized ? 'Restore viewport' : 'Maximize viewport'} onClick={() => state.setViewportMaximized(!state.viewportMaximized)}>{state.viewportMaximized ? <Minimize2 size={16} /> : <Maximize2 size={16} />}</button>
    </div>
    <div className="viewport-caption">
      <strong>{state.mode === 'physical' ? 'Registered analytical PCC' : 'Analytical PCC'}</strong>
      <span>Tube radius illustrative · coordinates in mm</span>
    </div>
    {state.mode === 'physical' && state.cloudMode !== 'off' && cloud && <div className="cloud-caption">
      {cloud.returned_count.toLocaleString()} / {cloud.total_test_count.toLocaleString()} test endpoints
      {state.cloudColor === 'error' && <span> · colour clipped at P95 {cloud.error_p95_mm.toFixed(2)} mm; max {cloud.error_max_mm.toFixed(2)} mm</span>}
    </div>}
    {loading && <div className="viewport-loading">Updating model…</div>}
    {!evaluation && !loading && <div className="viewport-empty">No scene available from the local API.</div>}
  </section>;
}
