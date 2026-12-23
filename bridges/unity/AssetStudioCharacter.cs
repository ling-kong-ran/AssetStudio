using System;
using System.Collections.Generic;
using UnityEngine;

// Moves a character and plays its state machine (states.controller). This file is yours: a later delivery leaves it as it is.
// With `keyboard` off, your own code sets `move` and calls Act().
[RequireComponent(typeof(CharacterController))]
public class AssetStudioCharacter : MonoBehaviour
{
    [Tooltip("WASD or arrows, Shift to run, Space to jump, and the keys listed on screen")]
    public bool keyboard = true;
    [Tooltip("List the keys on screen")]
    public bool showKeys;
    public float acceleration = 12f;
    public float turnSpeed = 12f;

    [Header("Made for these clips: the feet do not slide at these speeds (m/s)")]
    public float walkSpeed;
    public float runSpeed;
    [Header("When the jump clip leaves the floor, and for how long (s)")]
    public float takeoff;
    public float airtime;
    [Tooltip("States that Act() can start")]
    public string[] actions = new string[0];

    // Where to go, in metres per second. The blend of idle, walk and run follows the speed.
    [NonSerialized] public Vector3 move;

    static readonly Dictionary<string, KeyCode> Keys = new Dictionary<string, KeyCode> {
        { "jump", KeyCode.Space }, { "attack", KeyCode.J }, { "hit", KeyCode.H }, { "death", KeyCode.K } };
    CharacterController body;
    Animator animator;
    Vector3 velocity;
    string asked;
    int askedAt;
    float untilTakeoff = -1f;
    bool jumped;

    void Awake()
    {
        body = GetComponent<CharacterController>();
        animator = GetComponentInChildren<Animator>();
    }

    // Start a one-off move by the name of its state. It plays when a transition leads there from what is playing now.
    public void Act(string state)
    {
        if (asked != null) animator.ResetTrigger(asked);
        animator.SetTrigger(asked = state);
        askedAt = Time.frameCount;
    }

    bool Playing(string state)
    {
        return animator.IsInTransition(0) ? animator.GetNextAnimatorStateInfo(0).IsName(state) : animator.GetCurrentAnimatorStateInfo(0).IsName(state);
    }

    void Update()
    {
        if (keyboard) ReadKeys();
        // A move that could not start now does not start later by surprise.
        if (asked != null && Time.frameCount > askedAt + 1) { animator.ResetTrigger(asked); asked = null; }

        bool jumping = Playing("jump");
        if (jumping && !jumped && airtime > 0) untilTakeoff = takeoff;
        jumped = jumping;
        var flat = new Vector3(velocity.x, 0, velocity.z);
        flat = Vector3.MoveTowards(flat, Playing("locomotion") ? move : jumping ? flat : Vector3.zero, acceleration * Time.deltaTime);
        float up = body.isGrounded && velocity.y < 0 ? -1f : velocity.y;
        if (untilTakeoff >= 0)
        {
            untilTakeoff -= Time.deltaTime;
            // Up and down again in the time the clip spends off the floor.
            if (untilTakeoff < 0 && body.isGrounded) up = -Physics.gravity.y * airtime / 2f;
        }
        velocity = new Vector3(flat.x, up + Physics.gravity.y * Time.deltaTime, flat.z);
        body.Move(velocity * Time.deltaTime);
        if (flat.magnitude > 0.05f)
            animator.transform.rotation = Quaternion.Slerp(animator.transform.rotation, Quaternion.LookRotation(flat), Mathf.Min(1f, turnSpeed * Time.deltaTime));
        animator.SetFloat("speed", flat.magnitude);
    }

    KeyCode KeyFor(int index)
    {
        if (Keys.TryGetValue(actions[index], out var key)) return key;
        int number = 0;
        for (int i = 0; i < index; i++) if (!Keys.ContainsKey(actions[i])) number++;
        return KeyCode.Alpha1 + Mathf.Min(number, 8);
    }

    void ReadKeys()
    {
        float x = Axis(KeyCode.D, KeyCode.RightArrow) - Axis(KeyCode.A, KeyCode.LeftArrow);
        float z = Axis(KeyCode.W, KeyCode.UpArrow) - Axis(KeyCode.S, KeyCode.DownArrow);
        var way = Vector3.ClampMagnitude(new Vector3(x, 0, z), 1f);
        if (Camera.main != null) way = Quaternion.Euler(0, Camera.main.transform.eulerAngles.y, 0) * way;
        float slow = walkSpeed > 0 ? walkSpeed : runSpeed, fast = runSpeed > 0 ? runSpeed : walkSpeed;
        move = way * (Held(KeyCode.LeftShift) ? fast : slow);
        for (int i = 0; i < actions.Length; i++) if (Pressed(KeyFor(i))) Act(actions[i]);
    }

    static float Axis(KeyCode key, KeyCode other) { return Held(key) || Held(other) ? 1f : 0f; }

#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
    static UnityEngine.InputSystem.Controls.KeyControl Control(KeyCode key)
    {
        var name = key.ToString().Replace("Alpha", "Digit");
        var board = UnityEngine.InputSystem.Keyboard.current;
        return board == null ? null : board[(UnityEngine.InputSystem.Key)Enum.Parse(typeof(UnityEngine.InputSystem.Key), name)];
    }
    static bool Held(KeyCode key) { var c = Control(key); return c != null && c.isPressed; }
    static bool Pressed(KeyCode key) { var c = Control(key); return c != null && c.wasPressedThisFrame; }
#else
    static bool Held(KeyCode key) { return Input.GetKey(key); }
    static bool Pressed(KeyCode key) { return Input.GetKeyDown(key); }
#endif

    void OnGUI()
    {
        if (!showKeys) return;
        var text = walkSpeed > 0 || runSpeed > 0 ? "WASD   move\n" : "";
        if (walkSpeed > 0 && runSpeed > 0) text += "Shift   run\n";
        for (int i = 0; i < actions.Length; i++) text += KeyFor(i).ToString().Replace("Alpha", "") + "   " + actions[i] + "\n";
        GUI.Label(new Rect(24, 20, 400, 400), text, new GUIStyle(GUI.skin.label) { fontSize = 20 });
    }
}
