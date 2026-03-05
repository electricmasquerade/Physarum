#[compute]
#version 450

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;


struct Agent {
    float x;
    float y;
    float angle;
    float pad;
};

// the agent storage buffer - binding 0
layout(set = 0, binding = 0, std430) restrict coherent buffer AgentBuffer {
    Agent agents[];
};

// trail texture to read from - binding 1
layout(set = 0, binding = 1, r32f) uniform readonly image2D trail_read;

// trail texture to write to - binding 2
layout(set = 0, binding = 2, r32f) uniform writeonly image2D trail_write;

layout(push_constant, std430) uniform PushConstants {
    float sensor_angle;
    float sensor_distance;
    float move_speed;
    float turn_speed;
    float trail_deposit;
    float delta_time;
    int width;
    int height;
    int agent_count;
    float pad0;  // explicit padding to 40 bytes
    float pad1;  // explicit padding to 44 bytes
    float pad2;  // explicit padding to 48 bytes
};

float sense(Agent agent, float angle_offset){
    float sense_angle = agent.angle + angle_offset;
    vec2 sense_pos = vec2(agent.x, agent.y) + vec2(cos(sense_angle), sin(sense_angle)) * sensor_distance;

    sense_pos = mod(sense_pos, vec2(width, height)); // wrap around the edges
    return imageLoad(trail_read, ivec2(sense_pos)).r;
}

float hash(uint state) {
    state = state ^ 2747636419u;
    state = state * 2246822519u;
    state = state ^ (state >> 15);
    state = state * 2246822519u;
    state = state ^ (state >> 15);
    state = state * 2246822519u;
    return float(state) / 4294967295.0; // normalize to 0-1
}

void main() {
    // which agent is this thread responsible for?
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= uint(agent_count)) return;

    Agent agent = agents[idx];

    float f = sense(agent, 0.0);
    float f_left = sense(agent, sensor_angle);
    float f_right = sense(agent, -sensor_angle);

    //rotate based on sensor readings
    
    if (f > f_left && f > f_right) {
        // keep going straight
    } else if (f_left > f_right) {
        agent.angle += turn_speed * delta_time;
    } else if (f_right > f_left) {
        agent.angle -= turn_speed * delta_time;
    } else {
        // random turn if all sensors are equal
        float rand = hash(idx * 37476139u + uint(delta_time * 1000000.0)); // simple hash for randomness
        agent.angle += (rand - 0.5) * turn_speed * delta_time;
    }

    //move forward
    agent.x += cos(agent.angle) * move_speed * delta_time;
    agent.y += sin(agent.angle) * move_speed * delta_time;

    //wrap on edges
    agent.x = mod(agent.x, float(width));
    agent.y = mod(agent.y, float(height));

    //trail deposition
    ivec2 pos = ivec2(agent.x, agent.y);
    float current = imageLoad(trail_read, pos).r;
    imageStore(trail_write, pos, vec4(min(current + trail_deposit, 1.0), 0.0, 0.0, 0.0));


    
    agents[idx] = agent;
}