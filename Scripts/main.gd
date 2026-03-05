extends Node2D

# this stores the logic for the slime agents and trail buffers

var rd : RenderingDevice
var agent_num: int = 1000
# agents are stored as a gpu buffer, with each agent taking up 4 pixels (rgba) to store its position and direction
var agent_buffer: RID
# concentration can be stored as a normalized 0-1 buffer
var concentration_buffer: RID

#need two trail buffers to allow parallel processing (cannot modify buffer before next agent reads)
var trail_buffer_a: RID
var trail_buffer_b: RID
var write_to_a: bool = true

var width: int = 512
var height: int = 512

#shader vars
var agent_shader: RID
var agent_pipeline: RID
var diffusion_shader: RID
var diffusion_pipeline: RID

@export var sensor_angle: float = 0.4
@export var sensor_distance: float = 15.0
@export var move_speed: float = 50.0
@export var turn_speed: float = 2.0
@export var trail_deposit_amount: float = 0.1
@export var decay_rate: float = 0.01
@export var diffusion_rate: float = 0.5

var display_texture: ImageTexture
@onready var texture_rect: TextureRect = $CanvasLayer/TextureRect


# Called when the node enters the scene tree for the first time.
func _ready() -> void:
	# set width and height to the size of the viewport
	width = get_viewport().size.x
	height = get_viewport().size.y
	
	rd = RenderingServer.get_rendering_device()
	
	create_agents()
	create_trail_textures()
	create_pipelines()



# Called every frame. 'delta' is the elapsed time since the previous frame.
func _process(delta: float) -> void:
	var agent_uniform_set = create_agent_uniform_set()
	
	var push = PackedByteArray()
	push.resize(48)
	push.encode_float(0, sensor_angle)
	push.encode_float(4, sensor_distance)
	push.encode_float(8, move_speed)
	push.encode_float(12, turn_speed)
	push.encode_float(16, trail_deposit_amount)
	push.encode_float(20, delta)
	push.encode_float(24, width)
	push.encode_float(28, height)
	push.encode_s32(32, agent_num)
	push.encode_float(36, 0.0) # random seed for noise sampling
	push.encode_float(40, 0.0) # padding
	push.encode_float(44, 0.0) # padding
	
	

	
	var compute_list = rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(compute_list, agent_pipeline)
	rd.compute_list_bind_uniform_set(compute_list, agent_uniform_set, 0)
	rd.compute_list_set_push_constant(compute_list, push, push.size())
	rd.compute_list_dispatch(compute_list, int(ceil(agent_num / 64.0)), 1, 1) # dispatch enough workgroups to cover all agents (assuming 64 agents per workgroup)
	rd.compute_list_end()
	
	var diffusion_uniform_set = create_diffusion_uniform_set()
	var diffusion_push = PackedByteArray()
	diffusion_push.resize(16)
	diffusion_push.encode_float(0, decay_rate)
	diffusion_push.encode_float(4, diffusion_rate)
	diffusion_push.encode_s32(8, width)
	diffusion_push.encode_s32(12, height)
	
	compute_list = rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(compute_list, diffusion_pipeline)
	rd.compute_list_bind_uniform_set(compute_list, diffusion_uniform_set, 0)
	rd.compute_list_set_push_constant(compute_list, diffusion_push, diffusion_push.size())
	rd.compute_list_dispatch(compute_list, int(ceil(width / 8.0)), int(ceil(height / 8.0)), 1) # assuming 16x16 threads
	rd.compute_list_end()
	
	write_to_a = !write_to_a # swap trail buffer
	
	update_display()


func create_agents():
	# create a byte array to store agent data
	var agent_data := PackedByteArray()
	agent_data.resize(agent_num * 4 * 4) # 4 floats per agent, 4 bytes per float (x, y, heading, padding)
	
	for i in range(agent_num):
		var offset = i * 16 # 16 bytes per agent
		# initialize position randomly within the viewport
		var x = randf_range(0, width)
		var y = randf_range(0, height)
		var heading = randf_range(0, 2 * PI)
		
		agent_data.encode_float(offset, x)
		agent_data.encode_float(offset + 4, y)
		agent_data.encode_float(offset+8, heading)
		agent_data.encode_float(offset+12, 0) # padding
		
	agent_buffer = rd.storage_buffer_create(agent_data.size(), agent_data)

func create_trail_textures():
	# create two trail textures for double buffering
	var tf: RDTextureFormat = RDTextureFormat.new()
	tf.width = width
	tf.height = height
	tf.mipmaps = 1
	tf.format = RenderingDevice.DATA_FORMAT_R32_SFLOAT
	
	tf.usage_bits = (
	RenderingDevice.TEXTURE_USAGE_STORAGE_BIT |      # compute shader can write
	RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT |     # compute shader can sample
	RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT  # can read back if needed
	)	
	
	var empty_data := PackedByteArray()
	empty_data.resize(width * height * 4) # 4 bytes per pixel for R32_SFLOAT
	trail_buffer_a = rd.texture_create(tf, RDTextureView.new(), [empty_data])
	trail_buffer_b = rd.texture_create(tf, RDTextureView.new(), [empty_data])


func create_pipelines():
	# create compute pipelines for agent update and diffusion
	var agent_shader_file = load("res://agent_compute.glsl") as RDShaderFile
	if agent_shader_file == null:
		print("ERROR: Could not load agent shader file")
		return
	var agent_shader_spirv  = agent_shader_file.get_spirv()
	print("Vertex error: ", agent_shader_spirv.compile_error_vertex)
	print("Fragment error: ", agent_shader_spirv.compile_error_fragment)
	print("Compute error: ", agent_shader_spirv.compile_error_compute)
	
	if agent_shader_spirv.compile_error_compute != "":
		print("Agent shader failed to compile, aborting pipeline creation")
		return
	agent_shader = rd.shader_create_from_spirv(agent_shader_spirv)
	agent_pipeline = rd.compute_pipeline_create(agent_shader)
	
	#diffusion shader
	var diffusion_shader_file = load("res://diffusion_compute.glsl") as RDShaderFile
	var diffusion_shader_spirv  = diffusion_shader_file.get_spirv()
	diffusion_shader = rd.shader_create_from_spirv(diffusion_shader_spirv)
	diffusion_pipeline = rd.compute_pipeline_create(diffusion_shader)
	
func create_uniform(rd, type, binding, rids) -> RDUniform:
	var uniform = RDUniform.new()
	uniform.uniform_type = type
	uniform.binding = binding
	for rid in rids:
		uniform.add_id(rid)
	return uniform
	
func create_agent_uniform_set() -> RID:
	var agent_uniform = create_uniform(
	rd,
	RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER,
	0,
	[agent_buffer]
	)
	
	var trail_read_uniform = create_uniform(
	rd,
	RenderingDevice.UNIFORM_TYPE_IMAGE,
	1,
	[trail_buffer_a if write_to_a else trail_buffer_b]
	)
	
	var trail_write_uniform = create_uniform(
	rd,
	RenderingDevice.UNIFORM_TYPE_IMAGE,
	2,
	[trail_buffer_b if write_to_a else trail_buffer_a]
	)
	
	return rd.uniform_set_create(
	[agent_uniform, trail_read_uniform, trail_write_uniform],
	agent_pipeline,
	0
	)
	
func create_diffusion_uniform_set() -> RID:
	var trail_read_uniform = create_uniform(
	rd,
	RenderingDevice.UNIFORM_TYPE_IMAGE,
	0,
	[trail_buffer_a if write_to_a else trail_buffer_b]
	)
	
	var trail_write_uniform = create_uniform(
	rd,
	RenderingDevice.UNIFORM_TYPE_IMAGE,
	1,
	[trail_buffer_b if write_to_a else trail_buffer_a]
	)
	
	return rd.uniform_set_create(
	[trail_read_uniform, trail_write_uniform],
	diffusion_pipeline,
	0
	)

func update_display():
	# read back the current trail buffer and update the texture for display
	var current_trail_buffer = trail_buffer_a if write_to_a else trail_buffer_b
	var data = rd.texture_get_data(current_trail_buffer, 0)
	var image = Image.create_from_data(width, height, false, Image.FORMAT_RF, data)
	if display_texture == null:
		display_texture = ImageTexture.create_from_image(image)
		texture_rect.texture = display_texture
	else:
		display_texture.update(image)
