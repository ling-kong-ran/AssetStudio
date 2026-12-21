// Args: request.json result.json. Rebuilds the part hierarchy the way AssetStudioPrefab.AddJoints
// does (Unity space, X mirrored by the caller), drives AssetStudioJoint and records world points.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json.Nodes;
using AssetStudioTools;
using UnityEngine;

static class JointProbe
{
    static float[] Floats(JsonNode node) => node?.AsArray().Select(v => (float)v.GetValue<double>()).ToArray();
    static Vector3 Vec(float[] v) => new Vector3(v[0], v[1], v[2]);

    static void Main(string[] args)
    {
        // Unity documents AngleAxis(90, up) * forward == right. The stubs must agree.
        var right = Quaternion.AngleAxis(90, Vector3.up) * Vector3.forward - Vector3.right;
        if (right.magnitude > 1e-6f) throw new Exception("Stub quaternion convention differs from Unity");
        var request = JsonNode.Parse(File.ReadAllText(args[0]));
        var root = new Transform { name = "Root" };
        var parts = new Dictionary<string, Transform>();
        foreach (var (name, part) in request["parts"].AsObject())
        {
            var t = new Transform { name = name };
            t.SetParent(root, false);
            t.localPosition = Vec(Floats(part["position"]));
            parts[name] = t;
        }
        var joints = request["joints"].AsArray();
        foreach (var j in joints)
            if (j["parent"] != null) parts[(string)j["name"]].SetParent(parts[(string)j["parent"]], true);
        var driven = new Dictionary<string, AssetStudioJoint>();
        foreach (var j in joints.Where(j => (string)j["type"] != "fixed"))
        {
            var joint = new AssetStudioJoint { transform = parts[(string)j["name"]] };
            joint.Setup((string)j["type"], Floats(j["axis"]), Floats(j["origin"]), Floats(j["range"]), root);
            driven[(string)j["name"]] = joint;
        }
        var poses = new JsonArray();
        foreach (var pose in request["poses"].AsArray())
        {
            foreach (var joint in driven.Values) joint.Value = 0;
            var values = new JsonObject();
            foreach (var (name, value) in pose["values"].AsObject())
            {
                if (driven.TryGetValue(name, out var joint)) joint.Value = (float)value.GetValue<double>();
                values[name] = driven.ContainsKey(name) ? driven[name].Value : 0;
            }
            var points = new JsonObject();
            foreach (var (name, part) in request["parts"].AsObject())
                points[name] = new JsonArray(part["points"].AsArray().Select(p =>
                {
                    var w = root.InverseTransformPoint(parts[name].TransformPoint(Vec(Floats(p))));
                    return (JsonNode)new JsonArray(w.x, w.y, w.z);
                }).ToArray());
            poses.Add(new JsonObject { ["values"] = values, ["points"] = points });
        }
        var parents = new JsonObject();
        foreach (var j in joints)
            parents[(string)j["name"]] = parts[(string)j["name"]].parent == root ? "" : parts[(string)j["name"]].parent.name;
        File.WriteAllText(args[1], new JsonObject { ["poses"] = poses, ["parents"] = parents }.ToJsonString());
        Console.WriteLine("UNITY_JOINT_OK");
    }
}
