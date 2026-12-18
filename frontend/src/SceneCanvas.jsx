import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { AlertTriangle, Box, Camera, Loader2, Maximize2, Pause, Play, RotateCcw } from 'lucide-react';

const vector = values => new THREE.Vector3(...values);

export default function SceneCanvas({ report, compact = false, autoRotate = true, showLabels = !compact }) {
  const containerRef = useRef(null);
  const actionsRef = useRef(null);
  const rotatingRef = useRef(autoRotate);
  const [rotating, setRotating] = useState(autoRotate);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState('');
  const sceneData = report?.scene || (report?.schema ? report : null);

  useEffect(() => { rotatingRef.current = rotating; }, [rotating]);
  useEffect(() => { setRotating(autoRotate); rotatingRef.current = autoRotate; }, [autoRotate]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || !sceneData) return undefined;
    setReady(false); setError('');
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    } catch {
      setError('WebGL is unavailable. Enable hardware acceleration or try another browser; validation still works.');
      return undefined;
    }

    const world = new THREE.Scene();
    world.background = new THREE.Color(sceneData.background || '#0b0d10');
    const camera = new THREE.PerspectiveCamera(sceneData.camera?.fov || 45, 1, sceneData.camera?.near || 0.05, sceneData.camera?.far || 500);
    const initialPosition = vector(sceneData.camera?.position || [6, 5, 8]);
    const initialTarget = vector(sceneData.camera?.target || [0, 0, 0]);
    camera.position.copy(initialPosition);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    renderer.domElement.setAttribute('role', 'img');
    renderer.domElement.setAttribute('aria-label', `${sceneData.title}. ${sceneData.description || 'Interactive 3D scene'}`);
    renderer.domElement.tabIndex = 0;
    container.prepend(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(initialTarget);
    controls.enableDamping = true;
    controls.dampingFactor = 0.075;
    controls.minDistance = 0.35;
    controls.maxDistance = 250;
    controls.autoRotateSpeed = compact ? 0.55 : 0.75;
    controls.keyPanSpeed = 12;
    controls.listenToKeyEvents(renderer.domElement);

    world.add(new THREE.HemisphereLight(0xdce7ff, 0x25273b, 2.1));
    const key = new THREE.DirectionalLight(0xffffff, 3.2);
    key.position.set(4, 8, 6); world.add(key);
    const rim = new THREE.DirectionalLight(0x8fa8ff, 1.5);
    rim.position.set(-5, 2, -4); world.add(rim);

    const content = new THREE.Group();
    const labels = new THREE.Group();
    const helpers = new THREE.Group();
    world.add(content, labels, helpers);

    const materialFor = (object, extra = {}) => new THREE.MeshStandardMaterial({
      color: object.color || '#9db4ff', roughness: 0.38, metalness: 0.12,
      transparent: (object.opacity ?? 1) < 1, opacity: object.opacity ?? 1,
      side: THREE.DoubleSide, ...extra,
    });
    const transform = (object, data) => {
      object.position.fromArray(data.position || [0, 0, 0]);
      object.rotation.set(...(data.rotation || [0, 0, 0]));
      return object;
    };
    const label = (text, position, color = '#e8ebef') => {
      if (!showLabels || !text) return;
      const canvas = document.createElement('canvas');
      const context = canvas.getContext('2d');
      const font = '500 26px Inter, system-ui, sans-serif';
      context.font = font;
      const width = Math.min(512, Math.max(64, Math.ceil(context.measureText(text).width) + 34));
      canvas.width = width; canvas.height = 58;
      context.font = font;
      context.fillStyle = 'rgba(10, 13, 19, 0.88)';
      context.fillRect(0, 0, width, 58);
      context.strokeStyle = 'rgba(157, 180, 255, 0.28)'; context.lineWidth = 2; context.strokeRect(1, 1, width - 2, 56);
      context.fillStyle = color; context.textAlign = 'center'; context.textBaseline = 'middle';
      context.fillText(text, width / 2, 30, width - 16);
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false, depthWrite: false }));
      const height = compact ? 0.22 : 0.3;
      sprite.scale.set(height * width / 58, height, 1);
      sprite.position.copy(position); sprite.renderOrder = 20;
      labels.add(sprite);
    };

    const addObject = data => {
      const color = data.color || '#9db4ff';
      if (data.type === 'mesh') {
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.Float32BufferAttribute(data.positions.flat(), 3));
        geometry.setIndex(data.indices);
        geometry.computeVertexNormals(); geometry.computeBoundingSphere();
        const group = transform(new THREE.Group(), data);
        if (data.metadata?.kind === 'surface') {
          const solid = new THREE.Mesh(geometry, materialFor(data, {
            wireframe: false, transparent: true, opacity: (data.opacity ?? 1) * (data.wireframe ? 0.34 : 0.94), depthWrite: !data.wireframe,
          }));
          group.add(solid);
          if (data.wireframe) {
            const wire = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
              color, wireframe: true, transparent: true, opacity: 0.32 * (data.opacity ?? 1),
            }));
            group.add(wire);
          }
        } else {
          group.add(new THREE.Mesh(geometry, materialFor(data, { wireframe: !!data.wireframe })));
        }
        content.add(group);
        if (data.label) {
          geometry.computeBoundingBox();
          const center = geometry.boundingBox.getCenter(new THREE.Vector3()).add(vector(data.position || [0, 0, 0]));
          center.y = geometry.boundingBox.max.y + (data.position?.[1] || 0) + 0.35;
          label(data.label, center);
        }
      } else if (data.type === 'sphere') {
        const mesh = transform(new THREE.Mesh(new THREE.SphereGeometry(data.radius, data.segments, Math.max(8, Math.floor(data.segments / 2))), materialFor(data, {
          emissive: color, emissiveIntensity: 0.08,
        })), data);
        content.add(mesh); label(data.label, vector(data.position).add(new THREE.Vector3(0, data.radius + 0.28, 0)));
      } else if (data.type === 'box') {
        const mesh = transform(new THREE.Mesh(new THREE.BoxGeometry(...data.size), materialFor(data, { wireframe: !!data.wireframe })), data);
        content.add(mesh); label(data.label, vector(data.position).add(new THREE.Vector3(0, data.size[1] / 2 + 0.25, 0)));
      } else if (data.type === 'cylinder') {
        const mesh = transform(new THREE.Mesh(new THREE.CylinderGeometry(data.radius_top, data.radius_bottom, data.height, data.segments), materialFor(data, { wireframe: !!data.wireframe })), data);
        content.add(mesh); label(data.label, vector(data.position).add(new THREE.Vector3(0, data.height / 2 + 0.25, 0)));
      } else if (data.type === 'torus') {
        const mesh = transform(new THREE.Mesh(new THREE.TorusGeometry(data.radius, data.tube, data.tube_segments, data.segments), materialFor(data)), data);
        content.add(mesh); label(data.label, vector(data.position).add(new THREE.Vector3(0, data.radius + data.tube + 0.25, 0)));
      } else if (data.type === 'line' || data.type === 'points') {
        const geometry = new THREE.BufferGeometry().setFromPoints(data.points.map(vector));
        const object = data.type === 'line'
          ? new THREE.Line(geometry, new THREE.LineBasicMaterial({ color, transparent: true, opacity: data.opacity ?? 1 }))
          : new THREE.Points(geometry, new THREE.PointsMaterial({ color, size: data.size, sizeAttenuation: true, transparent: true, opacity: data.opacity ?? 1 }));
        content.add(transform(object, data));
      } else if (data.type === 'arrow') {
        const direction = vector(data.direction);
        const arrow = new THREE.ArrowHelper(direction.clone().normalize(), vector(data.position), direction.length(), color, data.head_length, data.head_width);
        content.add(arrow);
        label(data.label, vector(data.position).add(direction).add(new THREE.Vector3(0, 0.2, 0)));
      } else if (data.type === 'graph') {
        const group = transform(new THREE.Group(), data);
        const nodes = new Map(data.nodes.map(node => [node.id, node]));
        for (const edge of data.edges) {
          const source = vector(nodes.get(edge.source).position);
          const target = vector(nodes.get(edge.target).position);
          const direction = target.clone().sub(source);
          if (direction.lengthSq() < 1e-10) continue;
          const arrow = new THREE.ArrowHelper(direction.clone().normalize(), source, direction.length(), edge.color || '#65718a', 0.14, 0.08);
          arrow.line.material.transparent = true; arrow.line.material.opacity = 0.72;
          arrow.cone.material.transparent = true; arrow.cone.material.opacity = 0.85;
          group.add(arrow);
          if (edge.label) label(edge.label, source.clone().lerp(target, 0.55).add(new THREE.Vector3(0, 0.18, 0)), edge.color);
        }
        for (const node of data.nodes) {
          const sphere = new THREE.Mesh(new THREE.SphereGeometry(node.radius, 24, 16), new THREE.MeshStandardMaterial({
            color: node.color, emissive: node.color, emissiveIntensity: 0.28, roughness: 0.3, metalness: 0.18,
          }));
          sphere.position.fromArray(node.position); group.add(sphere);
          label(node.label, vector(node.position).add(new THREE.Vector3(0, node.radius + 0.25, 0)));
        }
        content.add(group);
      }
    };

    try {
      sceneData.objects.forEach(addObject);
    } catch (cause) {
      setError(`The validated scene could not be rendered: ${cause.message}`);
    }

    const fit = () => {
      content.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(content);
      if (box.isEmpty()) return;
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      const maximum = Math.max(size.x, size.y, size.z, 0.5);
      const direction = camera.position.clone().sub(controls.target);
      if (direction.lengthSq() < 1e-8) direction.set(6, 5, 8);
      direction.normalize();
      const distance = maximum / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) * 1.42;
      controls.target.copy(center);
      camera.position.copy(center).add(direction.multiplyScalar(distance));
      camera.near = Math.max(0.01, distance / 1000); camera.far = Math.max(500, distance * 20);
      camera.updateProjectionMatrix(); controls.update();

      helpers.traverse(object => {
        object.geometry?.dispose();
        for (const material of Array.isArray(object.material) ? object.material : (object.material ? [object.material] : [])) material.dispose();
      });
      helpers.clear();
      const grid = new THREE.GridHelper(Math.min(50, Math.max(10, maximum * 1.55)), 24, 0x34405a, 0x242c3a);
      grid.position.y = box.min.y - Math.max(0.08, maximum * 0.025);
      grid.material.transparent = true; grid.material.opacity = 0.32;
      helpers.add(grid);
    };
    const reset = () => {
      camera.position.copy(initialPosition); controls.target.copy(initialTarget); fit();
    };
    const capture = () => {
      renderer.render(world, camera);
      const link = document.createElement('a');
      link.download = `myst-${(sceneData.title || 'scene').toLowerCase().replace(/[^a-z0-9]+/g, '-')}.png`;
      link.href = renderer.domElement.toDataURL('image/png'); link.click();
    };
    actionsRef.current = { fit, reset, capture };
    fit();

    const resize = () => {
      const width = Math.max(1, container.clientWidth); const height = Math.max(1, container.clientHeight);
      camera.aspect = width / height; camera.updateProjectionMatrix(); renderer.setSize(width, height, false);
    };
    const observer = new ResizeObserver(resize); observer.observe(container); resize();
    const contextLost = event => { event.preventDefault(); setError('The graphics context was lost. Select the scene again to restart the renderer.'); };
    renderer.domElement.addEventListener('webglcontextlost', contextLost);
    let frame = 0;
    const animate = () => {
      frame = requestAnimationFrame(animate);
      controls.autoRotate = rotatingRef.current && !document.hidden;
      controls.update(); renderer.render(world, camera);
    };
    animate(); setReady(true);

    return () => {
      cancelAnimationFrame(frame); observer.disconnect(); controls.dispose();
      renderer.domElement.removeEventListener('webglcontextlost', contextLost);
      const geometries = new Set(); const materials = new Set(); const textures = new Set();
      world.traverse(object => {
        if (object.geometry) geometries.add(object.geometry);
        for (const material of Array.isArray(object.material) ? object.material : (object.material ? [object.material] : [])) {
          materials.add(material);
          for (const value of Object.values(material)) if (value?.isTexture) textures.add(value);
        }
      });
      geometries.forEach(item => item.dispose()); materials.forEach(item => item.dispose()); textures.forEach(item => item.dispose());
      renderer.renderLists.dispose(); renderer.dispose(); renderer.domElement.remove(); actionsRef.current = null;
    };
  }, [sceneData, compact, showLabels]);

  const action = name => actionsRef.current?.[name]?.();
  if (!sceneData) return <div className="scene-fallback"><Box size={30}/><strong>No renderable scene</strong><span>Validate a scene to see its geometry here.</span></div>;
  return <div className={`scene-canvas ${compact ? 'scene-canvas-compact' : ''}`} ref={containerRef}>
    {!ready && !error && <div className="scene-loading"><Loader2 size={20} className="spin"/> Building validated geometry…</div>}
    {error && <div className="scene-fallback scene-error"><AlertTriangle size={28}/><strong>3D renderer paused</strong><span>{error}</span></div>}
    <div className="scene-toolbar">
      <button type="button" onClick={() => setRotating(value => !value)} title={rotating ? 'Pause rotation' : 'Start rotation'} aria-label={rotating ? 'Pause rotation' : 'Start rotation'}>{rotating ? <Pause size={15}/> : <Play size={15}/>}</button>
      <button type="button" onClick={() => action('fit')} title="Frame scene" aria-label="Frame scene"><Maximize2 size={15}/></button>
      <button type="button" onClick={() => action('reset')} title="Reset camera" aria-label="Reset camera"><RotateCcw size={15}/></button>
      {!compact && <button type="button" onClick={() => action('capture')} title="Save PNG" aria-label="Save PNG"><Camera size={15}/></button>}
    </div>
    {!compact && <div className="scene-gesture-hint">Drag to orbit · Scroll to zoom · Right-drag to pan</div>}
  </div>;
}
