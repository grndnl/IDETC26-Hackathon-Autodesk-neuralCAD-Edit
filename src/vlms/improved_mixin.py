import cadquery as cq
import os
import json
from collections import Counter


class ImprovedHarnessMixin:
    """
    Model-agnostic harness improvements. Mixed into any VLM base
    (Anthropic, Gemini, OpenAI) to add:
      1. Geometry metadata grounding (extract_geometry_metadata)
      2. Diff-aware completion verification (check_geometry_diff)
      3. Metadata-injected prompt (cadquery_script)
      4. Diff-aware iteration loop (visual_update_loop)
    """

    def extract_geometry_metadata(self, step_file_path: str) -> str:
        """
        Structured JSON geometry metadata from a STEP file.
        Uses CadQuery's native API: geomType() for semantic face labels and
        siblings() for edge-adjacency (the same OCCT ancestor-mapping used in
        prior work, exposed through CadQuery's tested public interface).
        Thresholds are relative to model scale, so it generalizes.
        """
        try:
            shape = cq.importers.importStep(step_file_path)
            solid = shape.val() if hasattr(shape, "val") else shape

            # --- Part-level stats ---
            volume = round(solid.Volume(), 3)
            faces = solid.Faces()
            edges = solid.Edges()
            bbox = solid.BoundingBox()
            dx = round(bbox.xmax - bbox.xmin, 3)
            dy = round(bbox.ymax - bbox.ymin, 3)
            dz = round(bbox.zmax - bbox.zmin, 3)
            cx = round((bbox.xmax + bbox.xmin) / 2, 3)
            cy = round((bbox.ymax + bbox.ymin) / 2, 3)
            cz = round((bbox.zmax + bbox.zmin) / 2, 3)

            # --- Per-face analysis using CadQuery's native geomType() ---
            type_label = {
                "PLANE": "Planar",
                "CYLINDER": "Cylinder",
                "CONE": "Cone",
                "SPHERE": "Sphere",
            }

            face_records = []
            for i, face in enumerate(faces):
                try:
                    gt = face.geomType()
                    surf_type = type_label.get(gt, gt.title() if gt else "Other")
                    area = round(face.Area(), 3)
                    fbb = face.BoundingBox()
                    rec = {
                        "id": i,
                        "type": surf_type,
                        "area_mm2": area,
                        "center": [
                            round((fbb.xmax + fbb.xmin) / 2, 3),
                            round((fbb.ymax + fbb.ymin) / 2, 3),
                            round((fbb.zmax + fbb.zmin) / 2, 3),
                        ],
                    }
                    if surf_type == "Planar":
                        n = face.normalAt()
                        rec["normal"] = [round(n.x, 2),
                                         round(n.y, 2),
                                         round(n.z, 2)]
                    if surf_type == "Cylinder":
                        try:
                            from OCP.BRepAdaptor import BRepAdaptor_Surface
                            ad = BRepAdaptor_Surface(face.wrapped)
                            rec["radius_mm"] = round(ad.Cylinder().Radius(), 3)
                        except Exception:
                            pass
                    face_records.append(rec)
                except Exception:
                    face_records.append({"id": i, "type": "Unknown",
                                         "area_mm2": 0})

            # --- Adjacency via CadQuery's native siblings() ---
            adjacency = {i: set() for i in range(len(faces))}
            try:
                for i, face in enumerate(faces):
                    sib_compound = face.siblings(solid, "Edge", 1)
                    for sib in sib_compound.Faces():
                        for j, other in enumerate(faces):
                            if j != i and sib.isSame(other):
                                adjacency[i].add(j)
                                break
            except Exception:
                pass  # adjacency is best-effort

            # --- Filtering (relative to model scale, no hardcoded values) ---
            all_areas = [r["area_mm2"] for r in face_records
                         if r["area_mm2"] > 0]
            area_threshold = (max(all_areas) * 0.01) if all_areas else 0.0

            radius_counts = Counter(
                round(r.get("radius_mm", 0), 2)
                for r in face_records if r.get("type") == "Cylinder"
            )

            def keep(r):
                if r["area_mm2"] >= area_threshold:
                    return True
                if r.get("type") == "Cylinder":
                    rr = round(r.get("radius_mm", 0), 2)
                    if radius_counts.get(rr, 0) >= 2:
                        return True
                return False

            significant = [r for r in face_records if keep(r)]
            significant.sort(key=lambda x: x["area_mm2"], reverse=True)

            # Hard cap, but cap each repeated-radius group at 4 representatives
            MAX_FACES = 30
            top_faces = []
            group_seen = Counter()
            for r in significant:
                if len(top_faces) >= MAX_FACES:
                    break
                if r.get("type") == "Cylinder":
                    rr = round(r.get("radius_mm", 0), 2)
                    if radius_counts.get(rr, 0) >= 2 and group_seen[rr] >= 4:
                        continue
                    group_seen[rr] += 1
                top_faces.append(r)

            # --- Adjacency links between shown faces only ---
            top_ids = {r["id"] for r in top_faces}
            links = []
            seen_pairs = set()
            for r in top_faces:
                fi = r["id"]
                for adj in adjacency.get(fi, ()):
                    if adj in top_ids:
                        pair = tuple(sorted((fi, adj)))
                        if pair not in seen_pairs:
                            seen_pairs.add(pair)
                            links.append({"face_a": pair[0],
                                          "face_b": pair[1]})

            # --- Assemble output ---
            geometry_json = {
                "part_summary": {
                    "volume_mm3": volume,
                    "face_count": len(faces),
                    "edge_count": len(edges),
                    "bounding_box_mm": {"x": dx, "y": dy, "z": dz},
                    "center": [cx, cy, cz],
                },
                "faces": top_faces,
                "adjacency": links,
                "editing_rules": [
                    "Load model: shape = cq.importers.importStep(args['input_file'])",
                    "NEVER generate from scratch — always edit the loaded model",
                    "Use face IDs above to target specific geometry",
                    "A Cylinder adjacent to a Planar face is usually a hole or boss",
                    "Selectors: .faces('>Z') top, .faces('<Z') bottom, .faces('%CYLINDER') cylinders, .edges('%CIRCLE') circular edges",
                    f"Model center: ({cx}, {cy}, {cz})",
                ],
            }

            return (
                "=== GEOMETRY METADATA (Structured JSON) ===\n"
                + json.dumps(geometry_json, indent=2)
                + "\n=== END METADATA ==="
            )

        except Exception as e:
            import traceback
            return (
                f"(Metadata extraction failed: {e}\n{traceback.format_exc()}\n"
                f"Load with: shape = cq.importers.importStep(args['input_file']))"
            )

    def check_spatial_diff(self, input_step, output_step, input_stl=None,
                           output_stl=None):
        """
        Spatial-aware edit verification, reusing the benchmark's own voxel
        tooling (src.utils.evals_diff). Instead of only asking "did volume
        change?", it voxelizes input and output on a shared grid, computes the
        CHANGED-VOXEL region (symmetric difference), and reports:
        - whether ANY voxels changed (catches no-op edits of ANY type,
            including chamfers/fillets that barely change volume), and
        - WHERE the change is located (centroid + bbox of changed voxels),
            so the model can check the edit landed in the right place.
        Aligns with how Diff F1 is actually scored.
        """
        import numpy as np
        import open3d as o3d
        from src.utils import evals_diff as ed

        result = {"changed": False, "n_changed_voxels": 0,
                "change_centroid": None, "change_bbox": None, "message": ""}

        # We need STL meshes (voxelizer works on meshes). If the harness only
        # produced .step, convert on the fly.
        def _to_mesh(step_path, stl_path):
            if stl_path and os.path.exists(stl_path):
                m = o3d.io.read_triangle_mesh(stl_path)
                if len(m.vertices) > 0:
                    return m
            # fallback: convert step->stl via cadquery
            try:
                import cadquery as cq
                shp = cq.importers.importStep(step_path)
                tmp_stl = step_path.rsplit(".", 1)[0] + "_spatial.stl"
                cq.exporters.export(shp, tmp_stl)
                m = o3d.io.read_triangle_mesh(tmp_stl)
                return m if len(m.vertices) > 0 else None
            except Exception:
                return None

        in_mesh = _to_mesh(input_step, input_stl)
        out_mesh = _to_mesh(output_step, output_stl)
        if in_mesh is None or out_mesh is None:
            result["message"] = "Could not load meshes for spatial diff."
            return result

        # Shared voxel frame sized by the INPUT (reference), bounds cover both —
        # exactly the scorer's convention.
        voxel_size, min_bound, max_bound = ed._shared_voxel_frame(
            [in_mesh, out_mesh], voxel_divisor=128, size_meshes=[in_mesh])
        if voxel_size <= 0:
            result["message"] = "Degenerate geometry; cannot voxelize."
            return result
        dims = ed._grid_dims(voxel_size, min_bound, max_bound)
        if np.prod(dims, dtype=float) > ed._MAX_GRID_VOXELS:
            result["message"] = ("Output pathologically oversized vs input — "
                                "the edit drastically enlarged the model, "
                                "likely protruding geometry. Revise.")
            result["changed"] = True
            return result

        in_mask = ed._occupancy_mask(in_mesh, voxel_size, min_bound, max_bound, dims)
        out_mask = ed._occupancy_mask(out_mesh, voxel_size, min_bound, max_bound, dims)
        diff = np.logical_xor(in_mask, out_mask)   # voxels the edit changed
        n = int(diff.sum())
        result["n_changed_voxels"] = n

        if n == 0:
            result["changed"] = False
            result["message"] = (
                "SPATIAL CHECK: your edit changed ZERO voxels — the model is "
                "identical to the input. The edit did NOT apply (a selector "
                "likely matched nothing). Do NOT mark complete; inspect what "
                "your selector returned and target the correct geometry."
            )
            return result

        # locate the change: centroid + bbox in real coordinates
        idx = np.argwhere(diff)
        centroid_vox = idx.mean(axis=0)
        centroid_xyz = (np.asarray(min_bound) + centroid_vox * voxel_size).round(3)
        lo = (np.asarray(min_bound) + idx.min(axis=0) * voxel_size).round(3)
        hi = (np.asarray(min_bound) + idx.max(axis=0) * voxel_size).round(3)
        result["changed"] = True
        result["change_centroid"] = centroid_xyz.tolist()
        result["change_bbox"] = [lo.tolist(), hi.tolist()]
        result["message"] = (
            f"SPATIAL CHECK: your edit changed {n} voxels, centered at "
            f"{centroid_xyz.tolist()}, spanning {lo.tolist()} to {hi.tolist()}. "
            "Verify this location matches where the instruction asked for the "
            "edit (compare against the target feature's coordinates in the "
            "metadata). If the changed region is in the wrong place, your "
            "selector targeted the wrong geometry — revise."
        )
        return result

    def check_geometry_diff(self, input_step: str, output_step: str) -> dict:
        """
        Compare input vs output geometry to quantify what the edit changed.
        Follows CADSmith's kernel-metrics approach: exact volume / bounding-box /
        validity measurements from OpenCASCADE give the LLM precise dimensional
        feedback it can act on. Being deterministic, it avoids the self-
        confirmation bias documented when a model judges its own output.
        """
        result = {
            "changed": False,
            "volume_before": None,
            "volume_after": None,
            "volume_delta": None,
            "volume_pct_change": None,
            "bbox_changed": False,
            "face_count_before": None,
            "face_count_after": None,
            "valid_output": False,
            "message": "",
        }

        def _bbox_dims(bb):
            try:
                return (round(bb.xlen, 3), round(bb.ylen, 3), round(bb.zlen, 3))
            except Exception:
                return (
                    round(bb.xmax - bb.xmin, 3),
                    round(bb.ymax - bb.ymin, 3),
                    round(bb.zmax - bb.zmin, 3),
                )

        # --- Read input model ---
        try:
            in_shape = cq.importers.importStep(input_step)
            in_solid = in_shape.val() if hasattr(in_shape, "val") else in_shape
            v_before = in_solid.Volume()
            faces_before = len(in_solid.Faces())
            dims_before = _bbox_dims(in_solid.BoundingBox())
        except Exception as e:
            result["message"] = f"Could not read input model: {e}"
            return result

        # --- Read output model ---
        try:
            out_shape = cq.importers.importStep(output_step)
            out_solid = out_shape.val() if hasattr(out_shape, "val") else out_shape
            v_after = out_solid.Volume()
            faces_after = len(out_solid.Faces())
            dims_after = _bbox_dims(out_solid.BoundingBox())
            result["valid_output"] = True
        except Exception as e:
            result["message"] = (
                f"OUTPUT MODEL IS INVALID or missing ({e}). The edit did not "
                f"produce a valid CAD file. Fix your script so it exports a "
                f"valid model with cq.exporters.export(...) / show_object(...)."
            )
            return result

        # --- Deltas ---
        result["volume_before"] = round(v_before, 3)
        result["volume_after"] = round(v_after, 3)
        delta = v_after - v_before
        result["volume_delta"] = round(delta, 3)
        result["volume_pct_change"] = (
            round((delta / v_before) * 100, 2) if v_before else None
        )
        result["face_count_before"] = faces_before
        result["face_count_after"] = faces_after
        bbox_moved = dims_before != dims_after
        result["bbox_changed"] = bbox_moved

        # --- Did a meaningful change occur? (relative tolerance) ---
        volume_changed = abs(delta) > (abs(v_before) * 1e-4 + 1e-6)
        face_changed = faces_before != faces_after
        result["changed"] = bool(volume_changed or face_changed or bbox_moved)

        # --- Feedback message for the VLM ---
        if not result["changed"]:
            result["message"] = (
                "WARNING: your edit produced NO detectable change. "
                f"Volume unchanged ({result['volume_before']} mm3), "
                f"face count unchanged ({faces_before}), bounding box unchanged. "
                "The requested edit has NOT been performed. Do NOT mark the task "
                "complete. Revise your script so it actually modifies the model."
            )
        else:
            parts = []
            if volume_changed:
                parts.append(
                    f"volume {result['volume_before']} -> "
                    f"{result['volume_after']} mm3 "
                    f"({result['volume_pct_change']:+}%)"
                )
            if face_changed:
                parts.append(f"face count {faces_before} -> {faces_after}")
            if bbox_moved:
                parts.append(f"bounding box {dims_before} -> {dims_after}")
            result["message"] = (
                "Your edit changed the model: " + "; ".join(parts) + ". "
                "Compare this change against the instruction. If the change "
                "matches the requested location, size, and type of modification, "
                "you may mark complete. Otherwise, revise."
            )

        return result

    def cadquery_script(self, instruction_text, task_info_dict,
                        harness_script_file, output_dir, max_iters=10):
        """
        Override: inject geometry metadata into the initial prompt so the
        model understands the existing shape before editing, then run the
        diff-aware loop.
        """
        input_file = None
        for key in ("brep_start_path_step", "brep_start_path_stp"):
            if task_info_dict.get(key):
                input_file = task_info_dict[key]
                break

        metadata_block = ""
        if input_file:
            metadata_block = self.extract_geometry_metadata(input_file)

        conversation_instruction = f"""
        Given the following instruction and task information, generate a CadQuery Python function that accomplishes the task.
        The script that runs your function is provided for reference, as well as an example function, but you should only create your version of the function my_cad_function. Do not include any of the rest of the script.
        Once you have generated the function, it will be executed in CadQuery. You will then be provided with a rendering of the CAD model created by your function, and any prints, debug or error messages.
        You will then have the opportunity to refine your function based on this feedback, and it will be re-executed.
        Continue this process until the task is complete, or you reach the maximum number of iterations.

        If the task involves editing an existing model, the path to that model's .step file is passed to your function as args["input_file"], and is also listed as brep_start_path_step in the task information. Load it from args["input_file"] rather than hard-coding a path.

        The following GEOMETRY METADATA was extracted directly from the input model. Use it to identify which faces/edges to edit. Face IDs, types, positions, radii, and adjacency (which faces touch which) are provided. A Cylinder adjacent to a Planar face is typically a hole. Use this to target the correct geometry instead of guessing.

        {metadata_block}
        BEFORE writing any code, reason step by step in a field called "spatial_reasoning" (include it in your JSON response):
        1. TARGET: Which specific feature(s) does the instruction refer to? Name the exact face IDs and their coordinates from the metadata above.
        2. RELATIONSHIP: Use the adjacency links to confirm the target (e.g. a Cylinder face adjacent to a Planar face is a hole; the circular edge between them is the hole edge).
        3. OPERATION: What geometric change is required, and what is its expected signature? (A chamfer adds CONE faces; a fillet adds TORUS faces; a hole removes volume and adds a CYLINDER face; a boss adds volume.)
        4. LOCATION CHECK: State the approximate coordinates where the change should occur, so it can be verified against the spatial diff afterwards.
        Only after completing this reasoning, write my_cad_function.

        Return a json object with three fields. Do not include any other text outside of the json object in your response:
        'spatial_reasoning': your step-by-step reasoning from the 4 steps above (string).
        'complete': true if the task has been completed. IMPORTANT: This should only be judged by looking at the output from the last iteration, not whether a function has been returned this iteration. If there is no valid output that corresponds to the instruction, the task is not complete. The first iteration can never be complete. If this is true, then the current function will NOT be executed, and the function from the last iteration will be used.
        'my_cad_function': CadQuery python function as a string. Use the same definition and arguments as the example.
        Script:

        """

        return self.visual_update_loop(
            instruction_text=instruction_text,
            task_info_dict=task_info_dict,
            harness_script_file=harness_script_file,
            output_dir=output_dir,
            max_iters=max_iters,
            run_function=self.run_cadquery_script,
            conversation_instruction=conversation_instruction,
            input_file=input_file,
        )

    def generate_response(self, *args, **kwargs):
            """
            Retry + backoff wrapper for transient API failures (503 overload,
            429 rate limit, connection drops). Makes the harness resilient so
            one flaky server-side hiccup doesn't kill a whole run.
            """
            import time

            max_retries = 6
            base_delay = 5  # seconds

            last_err = None
            for attempt in range(max_retries):
                try:
                    return super().generate_response(*args, **kwargs)
                except Exception as e:
                    last_err = e
                    msg = str(e)
                    # only retry on transient errors; re-raise real bugs
                    transient = any(code in msg for code in
                                    ["503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED",
                                    "disconnected", "timeout", "Timeout"])
                    if not transient:
                        raise
                    wait = base_delay * (2 ** attempt)  # 5,10,20,40,80,160s
                    print(f"  [API retry {attempt+1}/{max_retries}] "
                        f"{msg[:70]} — waiting {wait}s")
                    time.sleep(wait)

            raise RuntimeError(
                f"generate_response failed after {max_retries} retries: {last_err}"
            )

    def visual_update_loop(self, instruction_text, task_info_dict,
                           harness_script_file, output_dir, max_iters=10,
                           run_function=None, conversation_instruction="",
                           output_script_key=None, input_file=None):
        """
        Diff-aware loop. After each execution we measure what actually changed
        (deterministic kernel metrics) and:
          - feed the change summary back to the model, and
          - override a false 'complete' when nothing actually changed.
        """
        import os.path as osp
        import shutil

        if run_function is None:
            raise ValueError("run_function must be provided to visual_update_loop")

        messages = []
        messages.append(conversation_instruction)
        harness_script = self.read_text_file(harness_script_file)
        messages.append(harness_script)
        messages.append("Instruction:")
        messages.append(instruction_text)
        messages.append("Task information:")
        messages.extend(self.load_task_info_dict(task_info_dict))
        messages.append("Last output rendering: None (this is the first iteration)")

        iters_remaining = max_iters
        token_count_accumulator = {}
        iter_count = 0
        script = ""

        output_step = osp.join(output_dir, "tmp.step")

        while iters_remaining > 0:
            messages.append(f"Iterations remaining: {iters_remaining}")
            whole_response = self.generate_response(
                self.create_messages(messages, sys=self.config["system_prompt"]),
                return_token_counts=True,
            )
            response = whole_response.response_json
            token_counts = whole_response.token_counts

            for k in token_counts.keys():
                token_count_accumulator[k] = token_count_accumulator.get(k, 0) + token_counts[k]

            if isinstance(response, str):
                if "```json" in response:
                    response = response.split("```json")[1].split("```")[0]
                try:
                    response = json.loads(response)
                except json.JSONDecodeError as e:
                    print(f"Error parsing response as json: {e}")
                    response = {}

            new_script = response.get("my_cad_function", "")
            complete = response.get("complete", False)

            # --- Diff-aware completion verification ---
            if complete:
                if iter_count == 0:
                    complete = False  # first iteration can never be complete
                
                elif input_file and os.path.exists(output_step):
                    diff = self.check_geometry_diff(input_file, output_step)
                    spatial = self.check_spatial_diff(input_file, output_step)
                    if (not diff["changed"] or not diff["valid_output"]
                            or not spatial["changed"]):
                        messages.append(
                            "You marked the task complete, but verification "
                            "shows the edit did not apply correctly. "
                            + diff["message"] + " " + spatial["message"]
                        )
                        complete = False
                if complete:
                    print("Task completed (verified).")
                    break

            if new_script:
                script = new_script

            program_output = run_function(
                script, harness_script_file, output_dir, input_file=input_file
            )

            # --- Measure what changed, feed it back ---
            diff_message = ""
            spatial_message = ""
            if input_file and os.path.exists(output_step):
                diff = self.check_geometry_diff(input_file, output_step)
                diff_message = diff["message"]
                spatial = self.check_spatial_diff(input_file, output_step)
                spatial_message = spatial["message"]

            # logging
            iteration_dir = os.path.join(output_dir, "iteration_output")
            os.makedirs(iteration_dir, exist_ok=True)
            iteration_text_file = os.path.join(iteration_dir, f"{iter_count}_response.txt")
            with open(iteration_text_file, 'w', encoding='utf-8') as f:
                f.write("Thinking text:\n")
                f.write(whole_response.thinking_text or "")
                f.write("\n\nGenerated script:\n")
                f.write(script)
                f.write("\n\nProgram output:\n")
                f.write(program_output)
                f.write("\n\nGeometry diff:\n")
                f.write(diff_message)
                image_fn = osp.join(output_dir, "tmp.png")
                if os.path.exists(image_fn):
                    shutil.copy(image_fn, osp.join(iteration_dir, f"{iter_count}_output.png"))

            # feedback to model
            messages.append("Program output from last iteration:")
            messages.append(program_output)
            messages.append("Geometry change verification (deterministic):")
            messages.append(diff_message if diff_message else "No diff available.")
            messages.append("Spatial change verification (voxel-level, where the edit landed):")
            messages.append(spatial_message if spatial_message else "No spatial diff available.")
            messages.append("Visual output from last iteration:")
            image_fn = osp.join(output_dir, "tmp.png")
            messages.append(image_fn if os.path.exists(image_fn) else "None")
            messages.append("The function that you produced from the last iteration:")
            messages.append(script)

            iters_remaining -= 1
            iter_count += 1

        # cost accounting
        input_tokens = float(token_count_accumulator.get("input_tokens", 0))
        output_tokens = (float(token_count_accumulator.get("output_tokens", 0))
                         + float(token_count_accumulator.get("thinking_tokens", 0)))
        token_count_accumulator["cost_estimate"] = (
            self.config["1m_token_cost_input"] * input_tokens / 1e6
            + self.config["1m_token_cost_output"] * output_tokens / 1e6
        )

        return_dict = {"token_counts": token_count_accumulator}
        if output_script_key is not None:
            return_dict[output_script_key] = script
        return return_dict